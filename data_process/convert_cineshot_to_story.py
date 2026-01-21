#!/usr/bin/env python3
import argparse
import json
import os
import re
import time
from typing import Any, Dict, List, Tuple

import requests


CHAR_TAG_DEFAULT = "realistic_human"
JSON_RE = re.compile(r"\{.*\}", re.S)
CHAR_RE = re.compile(r"<c_(\d+)>")


def _format_dialogue(dialogue: Any) -> str:
    if not dialogue:
        return ""
    if isinstance(dialogue, str):
        return dialogue.strip()
    if isinstance(dialogue, list):
        lines = []
        for item in dialogue:
            if isinstance(item, dict):
                speaker = str(item.get("speaker", "")).strip()
                content = str(item.get("content", "")).strip()
                if speaker and content:
                    lines.append(f"{speaker}: {content}")
                elif content:
                    lines.append(content)
            else:
                lines.append(str(item))
        return "\n".join(lines).strip()
    return str(dialogue).strip()


def _build_characters(char_list: List[Dict[str, Any]]) -> Tuple[Dict[str, Dict[str, Any]], Dict[int, str]]:
    characters: Dict[str, Dict[str, Any]] = {}
    id_to_key: Dict[int, str] = {}
    for ch in char_list or []:
        try:
            cid = int(ch.get("id"))
        except Exception:
            continue
        key = f"c_{cid}"
        id_to_key[cid] = key
        entry = {
            "tag": ch.get("tag", CHAR_TAG_DEFAULT),
            "name_ch": key,
            "name_en": key,
            "prompt_ch": ch.get("appearance", "") or "",
            "prompt_en": ch.get("prompt_en", "") or "",
            "num_of_appearances": 0,
        }
        # Preserve original character metadata when available
        for k in ("appearance", "role", "timbre", "image"):
            if k in ch:
                entry[k] = ch[k]
        characters[key] = entry
    return characters, id_to_key


def _extract_char_keys(texts: List[str], id_to_key: Dict[int, str]) -> List[str]:
    ids = set()
    for t in texts:
        if not t:
            continue
        for m in CHAR_RE.findall(t):
            try:
                ids.add(int(m))
            except Exception:
                continue
    keys = [id_to_key.get(i, f"c_{i}") for i in sorted(ids)]
    return keys


def _build_prompt(
    image_prompt: str,
    video_prompt: str,
    dialogue_text: str,
    characters: Dict[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    char_lines = []
    for key, info in characters.items():
        appearance = info.get("prompt_ch") or info.get("appearance") or ""
        role = info.get("role") or ""
        parts = [f"{key}"]
        if appearance:
            parts.append(f"外观: {appearance}")
        if role:
            parts.append(f"身份/角色: {role}")
        char_lines.append("；".join(parts))
    chars_block = "\n".join(f"- {line}" for line in char_lines) if char_lines else "无"
    dialogue_text = dialogue_text if dialogue_text else "无"

    system = (
        "你是分镜文本解析助手。"
        "只输出一个 JSON 对象，且必须是合法 JSON。"
        "语言使用中文。"
    )
    user = (
        "请根据以下信息，为这个分镜生成四个字段：\n"
        "- plot: 具体情节（发生了什么）\n"
        "- setting: 叙事背景/场景/角色/色调/氛围等（不要写镜头运动）\n"
        "- perspective: 镜头机位/景别/视角/运动\n"
        "- static: 静态镜头描述（画面里主体与动作的静态呈现）\n\n"
        "要求：\n"
        "1) 仅使用给定信息，不要虚构新角色或新场景。\n"
        "2) 如果有角色占位符 <c_0>，请保持占位符不变。\n"
        "3) 只输出 JSON，不要额外说明。\n\n"
        f"角色信息（可引用外观和身份）：\n{chars_block}\n\n"
        f"分镜首帧图提示词:\n{image_prompt}\n\n"
        f"分镜视频提示词:\n{video_prompt}\n\n"
        f"对白:\n{dialogue_text}\n"
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def _load_env_file(path: str) -> Dict[str, str]:
    if not path or not os.path.exists(path):
        return {}
    data: Dict[str, str] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            key, val = s.split("=", 1)
            key = key.strip()
            if not key:
                continue
            data[key] = val.strip().strip('"').strip("'")
    return data


def _build_request_url(endpoint: str, deployment: str, api_version: str, api_style: str) -> str:
    base = endpoint.rstrip("/")
    if api_style == "openai":
        if base.endswith("/v1"):
            return f"{base}/chat/completions"
        return f"{base}/v1/chat/completions"
    return f"{base}/openai/deployments/{deployment}/chat/completions?api-version={api_version}"


def _infer_api_style(endpoint: str) -> str:
    base = endpoint.lower()
    if "openai.azure.com" in base or "/openai" in base or "azure.com" in base:
        return "azure"
    if base.endswith("/v1") or "/v1/" in base:
        return "openai"
    return "openai"


def _chat_completion(
    endpoint: str,
    deployment: str,
    api_version: str,
    api_key: str,
    messages: List[Dict[str, Any]],
    model: str = "",
    temperature: float = 0.2,
    max_tokens: int = 512,
    response_format: Dict[str, Any] = None,
    timeout: int = 60,
    retries: int = 3,
    retry_sleep: float = 2.0,
    api_style: str = "auto",
) -> str:
    if api_style == "auto":
        api_style = _infer_api_style(endpoint)
    url = _build_request_url(endpoint, deployment, api_version, api_style)
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["api-key"] = api_key
        headers["Authorization"] = f"Bearer {api_key}"
    payload: Dict[str, Any] = {
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if model:
        payload["model"] = model
    if response_format:
        payload["response_format"] = response_format

    last_err = None
    for _ in range(retries):
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
            if resp.status_code != 200:
                if response_format and resp.status_code in (400, 404, 422):
                    response_format = None
                    payload.pop("response_format", None)
                    last_err = f"HTTP {resp.status_code}: {resp.text}"
                    time.sleep(retry_sleep)
                    continue
                last_err = f"HTTP {resp.status_code}: {resp.text}"
                time.sleep(retry_sleep)
                continue
            data = resp.json()
            return data["choices"][0]["message"]["content"]
        except Exception as e:
            last_err = str(e)
            time.sleep(retry_sleep)
    raise RuntimeError(f"Azure OpenAI request failed: {last_err}")


def _to_lc_messages(messages: List[Dict[str, Any]]):
    from langchain_core.messages import HumanMessage, SystemMessage

    lc_messages = []
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content", "")
        if role == "system":
            lc_messages.append(SystemMessage(content=content))
        else:
            lc_messages.append(HumanMessage(content=content))
    return lc_messages


def _langchain_chat_completion(
    endpoint: str,
    deployment: str,
    api_version: str,
    api_key: str,
    messages: List[Dict[str, Any]],
    temperature: float = 0.2,
    max_tokens: int = 512,
    default_headers: Dict[str, Any] = None,
    extra_body: Dict[str, Any] = None,
) -> str:
    try:
        from langchain_openai import AzureChatOpenAI
    except Exception as e:
        raise RuntimeError("Missing langchain_openai. Install it to use --use-langchain.") from e

    llm_model = AzureChatOpenAI(
        openai_api_type="azure",
        openai_api_version=api_version,
        azure_endpoint=endpoint,
        openai_api_key=api_key,
        deployment_name=deployment,
        max_tokens=max_tokens,
        temperature=temperature,
        default_headers=default_headers or None,
        extra_body=extra_body or None,
    )
    response = llm_model.invoke(_to_lc_messages(messages))
    return getattr(response, "content", "") if response is not None else ""


def _parse_json(text: str) -> Dict[str, Any]:
    try:
        return json.loads(text)
    except Exception:
        match = JSON_RE.search(text)
        if match:
            return json.loads(match.group(0))
    raise ValueError("Failed to parse JSON from model response")


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert CineShotBench sample_video.json to ViStory-style story.json")
    parser.add_argument("--input", required=True, help="Path to sample_video.json")
    parser.add_argument("--output", required=True, help="Path to output story.json")
    parser.add_argument("--endpoint", default=None, help="Azure/OpenAI endpoint")
    parser.add_argument("--deployment", default=None, help="Azure deployment name (ignored for OpenAI style)")
    parser.add_argument("--api-version", default=None, help="Azure OpenAI API version")
    parser.add_argument("--api-key", default=None, help="API key")
    parser.add_argument("--model", default="gpt-5.2", help="Model name (optional for Azure)")
    parser.add_argument("--max-shots", type=int, default=0, help="Process only the first N shots (0 = all)")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--json-mode", action="store_true", help="Send response_format json_object")
    parser.add_argument("--copy-to-en", action="store_true", help="Copy Chinese fields to en as fallback")
    parser.add_argument("--env-file", default=".env", help="Optional .env file to load defaults")
    parser.add_argument("--api-style", default="auto", choices=["auto", "azure", "openai"], help="Request style")
    parser.add_argument("--use-langchain", action="store_true", help="Use langchain_openai AzureChatOpenAI")
    parser.add_argument("--headers-json", default="", help="JSON for default headers")
    parser.add_argument("--extra-body-json", default="", help="JSON for extra_body")
    parser.add_argument("--logid", default=None, help="X-TT-LOGID header value")
    parser.add_argument("--thinking", action="store_true", help="Enable thinking extra_body")
    parser.add_argument("--thinking-budget", type=int, default=2000, help="thinking budget_tokens")
    args = parser.parse_args()

    env = {}
    env.update(_load_env_file(args.env_file))
    env.update(os.environ)

    endpoint = args.endpoint or env.get("AZURE_ENDPOINT") or env.get("OPENAI_BASE_URL") or env.get("BASE_URL")
    deployment = args.deployment or env.get("DEPLOYMENT_NAME")
    api_version = args.api_version or env.get("OPENAI_API_VERSION") or "2024-02-15-preview"
    api_key = args.api_key or env.get("OPENAI_API_KEY") or env.get("API_KEY")

    if not endpoint:
        raise SystemExit("Missing endpoint. Provide --endpoint or set AZURE_ENDPOINT/OPENAI_BASE_URL.")
    if not api_key:
        raise SystemExit("Missing api key. Provide --api-key or set OPENAI_API_KEY/API_KEY.")
    if args.api_style in ("azure", "auto") and not deployment:
        # Deployment is required for Azure style; OpenAI style ignores it.
        if _infer_api_style(endpoint) == "azure":
            raise SystemExit("Missing deployment. Provide --deployment or set DEPLOYMENT_NAME.")

    default_headers = {}
    if args.headers_json:
        try:
            default_headers.update(json.loads(args.headers_json))
        except Exception as e:
            raise SystemExit(f"Invalid --headers-json: {e}")
    logid = args.logid or env.get("X_TT_LOGID") or env.get("TT_LOGID")
    if logid:
        default_headers.setdefault("X-TT-LOGID", logid)

    extra_body = {}
    if args.extra_body_json:
        try:
            extra_body.update(json.loads(args.extra_body_json))
        except Exception as e:
            raise SystemExit(f"Invalid --extra-body-json: {e}")
    if args.thinking:
        extra_body.setdefault("thinking", {"include_thoughts": True, "budget_tokens": args.thinking_budget})
    if not extra_body:
        extra_body = None

    with open(args.input, "r", encoding="utf-8") as f:
        src = json.load(f)

    characters, id_to_key = _build_characters(src.get("characters", []))
    video_items = src.get("video", [])

    if args.max_shots and args.max_shots > 0:
        video_items = video_items[: args.max_shots]

    shots_out = []
    for idx, item in enumerate(video_items, start=1):
        image_prompt = str(item.get("image", "") or "")
        video_prompt = str(item.get("video", "") or "")
        dialogue_text = _format_dialogue(item.get("dialogue", []))

        messages = _build_prompt(image_prompt, video_prompt, dialogue_text, characters)
        response_format = {"type": "json_object"} if args.json_mode else None
        if args.use_langchain:
            resp = _langchain_chat_completion(
                endpoint=endpoint,
                deployment=deployment or "",
                api_version=api_version,
                api_key=api_key,
                messages=messages,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                default_headers=default_headers,
                extra_body=extra_body,
            )
        else:
            resp = _chat_completion(
                endpoint=endpoint,
                deployment=deployment or "",
                api_version=api_version,
                api_key=api_key,
                messages=messages,
                model=args.model,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                response_format=response_format,
                api_style=args.api_style,
            )
        data = _parse_json(resp)

        plot = str(data.get("plot", "") or "")
        setting = str(data.get("setting", "") or "")
        perspective = str(data.get("perspective", "") or "")
        static = str(data.get("static", "") or "")

        char_keys = _extract_char_keys([image_prompt, video_prompt, dialogue_text], id_to_key)
        for ck in char_keys:
            if ck in characters:
                characters[ck]["num_of_appearances"] += 1

        en_plot = plot if args.copy_to_en else ""
        en_setting = setting if args.copy_to_en else ""
        en_perspective = perspective if args.copy_to_en else ""
        en_static = static if args.copy_to_en else ""

        shot = {
            "index": idx,
            "Plot Correspondence": {"ch": plot, "en": en_plot},
            "Setting Description": {"ch": setting, "en": en_setting},
            "Shot Perspective Design": {"ch": perspective, "en": en_perspective},
            "Characters Appearing": {"ch": char_keys, "en": char_keys},
            "Static Shot Description": {"ch": static, "en": en_static},
        }
        # Preserve original video item fields
        for k, v in item.items():
            if k in shot:
                continue
            shot[k] = v
        shots_out.append(shot)

    story_type = {"ch": str(src.get("summary", "") or ""), "en": ""}
    output_obj = {
        "Story_type": story_type,
        "Characters": characters,
        "Shots": shots_out,
        "source_key": src.get("key", ""),
        "source_script": src.get("script", ""),
    }

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(output_obj, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()

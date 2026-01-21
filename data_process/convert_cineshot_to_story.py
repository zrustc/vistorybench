#!/usr/bin/env python3
import argparse
import json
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


def _azure_chat_completion(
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
) -> str:
    url = f"{endpoint.rstrip('/')}/openai/deployments/{deployment}/chat/completions?api-version={api_version}"
    headers = {
        "Content-Type": "application/json",
        "api-key": api_key,
    }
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
                last_err = f"HTTP {resp.status_code}: {resp.text}"
                time.sleep(retry_sleep)
                continue
            data = resp.json()
            return data["choices"][0]["message"]["content"]
        except Exception as e:
            last_err = str(e)
            time.sleep(retry_sleep)
    raise RuntimeError(f"Azure OpenAI request failed: {last_err}")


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
    parser.add_argument("--endpoint", required=True, help="Azure OpenAI endpoint, e.g. https://xxx.openai.azure.com")
    parser.add_argument("--deployment", required=True, help="Azure OpenAI deployment name")
    parser.add_argument("--api-version", default="2024-02-15-preview", help="Azure OpenAI API version")
    parser.add_argument("--api-key", required=True, help="Azure OpenAI API key")
    parser.add_argument("--model", default="gpt-5.2", help="Model name (optional for Azure)")
    parser.add_argument("--max-shots", type=int, default=0, help="Process only the first N shots (0 = all)")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--json-mode", action="store_true", help="Send response_format json_object")
    parser.add_argument("--copy-to-en", action="store_true", help="Copy Chinese fields to en as fallback")
    args = parser.parse_args()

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
        resp = _azure_chat_completion(
            endpoint=args.endpoint,
            deployment=args.deployment,
            api_version=args.api_version,
            api_key=args.api_key,
            messages=messages,
            model=args.model,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            response_format=response_format,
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

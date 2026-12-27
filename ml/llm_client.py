"""国内开源大模型统一调用层(OpenAI 兼容协议, 仅用标准库)。

支持后端:
  mock       离线规则实现, 无网络也能跑通全流程(默认)
  dashscope  通义千问 Qwen 系列(阿里云百炼, OpenAI 兼容模式)
  deepseek   DeepSeek 系列(深度求索, 开源权重 + 官方 API)
  zhipu      智谱 GLM 系列(GLM-4 / GLM-4-9B 开源权重)
  local      本地 vLLM / Ollama 部署的开源模型(Qwen2.5-7B-Instruct 等)

环境变量:
  LLM_BACKEND=local LLM_BASE_URL=http://127.0.0.1:8000/v1 LLM_MODEL=Qwen2.5-7B-Instruct
  LLM_API_KEY=sk-xxx
"""
import json
import os
import re
import urllib.error
import urllib.request

PROFILES = {
    "mock": ("mock://offline", "offline-mock"),
    "dashscope": ("https://dashscope.aliyuncs.com/compatible-mode/v1", "qwen2.5-7b-instruct"),
    "deepseek": ("https://api.deepseek.com/v1", "deepseek-chat"),
    "zhipu": ("https://open.bigmodel.cn/api/paas/v4", "glm-4-9b-chat"),
    "local": ("http://127.0.0.1:8000/v1", "Qwen2.5-7B-Instruct"),
    "ollama": ("http://127.0.0.1:11434/v1", "qwen2.5:7b"),
}

TRIGGER_WORDS = {
    "ad": ("微信", "代写", "刷单", "返利", "代理"),
    "abuse": ("脑子", "笑死", "滚", "丢人", "配"),
    "privacy": ("身份证", "手机号", "住址", "钥匙"),
}
EVIDENCE_PAD = 6


def _post_json(url, payload, api_key, timeout=30):
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {api_key}"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


ALLOWED_LABELS = {"normal", "ad", "abuse", "privacy"}
REPAIR_PROMPT = (
    "上一次输出不符合 JSON/schema 要求。请只返回 JSON 对象，不要 Markdown 代码块，"
    "字段严格为 label、confidence、evidence；label 只能是 "
    "normal/ad/abuse/privacy，confidence 必须是 0 到 1 的数字，evidence 必须是字符串。"
)


def _parse_json_object(raw):
    """去掉 Markdown 围栏后，从第一个 { 到最后一个 } 解析 JSON 对象。

    解析失败或不是对象时抛 ValueError，由 moderate 记录并重试。
    """
    if not isinstance(raw, str):
        raise ValueError("model response is not a string")
    text = raw.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("no JSON object found in model response")
    candidate = text[start:end + 1]
    try:
        obj = json.loads(candidate)
    except (ValueError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid JSON: {exc}") from exc
    return obj


def _validate_object(obj):
    """校验审核结果 schema；合法返回 None，不合法返回可记录的 error。"""
    if not isinstance(obj, dict):
        return "response JSON must be an object"
    label = obj.get("label")
    if not isinstance(label, str) or label not in ALLOWED_LABELS:
        return "label must be one of normal/ad/abuse/privacy"
    confidence = obj.get("confidence")
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        return "confidence must be an int or float (bool is not allowed)"
    if not 0 <= confidence <= 1:
        return "confidence must be between 0 and 1"
    evidence = obj.get("evidence")
    if not isinstance(evidence, str):
        return "evidence must be a string"
    return None


def extract_evidence(text, label):
    """从原文中抽取出触发该标签的证据片段。

    审核结果必须可回溯: 返回的片段要真的出现在原文里, 且尽量覆盖命中词。
    """
    if label == "normal":
        return ""
    return extract_evidence_with_status(text, label)[0]


def _first_trigger(text, label):
    """返回该标签第一个触发词的 (start, end)；没有命中返回 None。"""
    triggers = TRIGGER_WORDS.get(label, ())
    best = None
    for word in triggers:
        pos = text.find(word)
        if pos >= 0 and (best is None or pos < best[0]):
            best = (pos, pos + len(word))
    return best


def extract_evidence_with_status(text, label):
    """返回 (evidence, status)。

    status:
      normal  - normal 标签，空证据；
      matched - 包含首次触发词的原文连续窗口；
      no_match- 非 normal 但找不到触发词，安全返回空证据并标记。
    """
    if label == "normal":
        return "", "normal"
    if label not in TRIGGER_WORDS:
        return "", "no_match"
    hit = _first_trigger(text, label)
    if hit is None:
        return "", "no_match"
    start, end = hit
    left = max(0, start - EVIDENCE_PAD)
    right = min(len(text), end + EVIDENCE_PAD)
    return text[left:right], "matched"


class LLMClient:
    def __init__(self, backend=None, base_url=None, model=None, api_key=None,
                 max_attempts=3, max_network_attempts=3):
        if int(max_attempts) < 1:
            raise ValueError("max_attempts must be >= 1")
        if int(max_network_attempts) < 1:
            raise ValueError("max_network_attempts must be >= 1")
        requested = (backend or os.getenv("LLM_BACKEND", "mock")).lower()
        self.requested_backend = requested
        self.backend_fallback = None
        if requested in PROFILES:
            self.backend = requested
        else:
            # 未知 backend 不能落到 local；明确降级到离线 mock 并保留原因。
            self.backend = "mock"
            self.backend_fallback = f"unknown_backend:{requested}"
        default_url, default_model = PROFILES[self.backend]
        self.base_url = (base_url or os.getenv("LLM_BASE_URL") or default_url).rstrip("/")
        if self.backend == "mock":
            self.model = model or "offline-mock"
        else:
            self.model = model or os.getenv("LLM_MODEL") or default_model
        self.api_key = api_key or os.getenv("LLM_API_KEY", "EMPTY")
        self.max_attempts = int(max_attempts)
        self.max_network_attempts = int(max_network_attempts)
        self.calls = 0
        self._last_chat_mode = "mock" if self.backend == "mock" else "online"
        self._last_network_attempts = 0
        self._last_transport_degraded = bool(self.backend_fallback)
        self._last_transport_error = self.backend_fallback

    # ---------- 低层 ----------
    def chat(self, messages, temperature=0.2, max_tokens=512):
        self.calls += 1
        self._last_network_attempts = 0
        if self.backend == "mock":
            self._last_chat_mode = "mock"
            self._last_transport_degraded = bool(self.backend_fallback)
            self._last_transport_error = self.backend_fallback
            return self._mock(messages)
        payload = {"model": self.model, "messages": messages,
                   "temperature": temperature, "max_tokens": max_tokens}
        last_exc = None
        for attempt in range(1, self.max_network_attempts + 1):
            self._last_network_attempts = attempt
            try:
                data = _post_json(
                    f"{self.base_url}/chat/completions", payload, self.api_key
                )
                self._last_chat_mode = "online"
                self._last_transport_degraded = False
                self._last_transport_error = None
                return data["choices"][0]["message"]["content"]
            except (urllib.error.URLError, TimeoutError, KeyError, ValueError) as exc:
                last_exc = exc
        # 线上模型重试耗尽后自动降级，保证课堂演示不中断；该次调用会被标记为 degraded。
        self._last_chat_mode = "mock"
        self._last_transport_degraded = True
        self._last_transport_error = f"network_error:{type(last_exc).__name__}"
        return self._mock(messages)

    def _mock(self, messages):
        """离线替身: 用规则模拟结构化输出, 便于无 GPU 环境跑通。"""
        system = messages[0]["content"] if messages else ""
        text = messages[-1]["content"]
        if "解释生成器" in system:
            m = re.search(r"依据: (.+)$", text)
            return f"因为你关注{m.group(1) if m else '相关内容'}，所以为你推荐。"
        label = next(
            (
                candidate for candidate in ("ad", "abuse", "privacy")
                if any(word in text for word in TRIGGER_WORDS[candidate])
            ),
            "normal",
        )
        evidence = extract_evidence(text, label)
        return json.dumps({"label": label, "confidence": 0.62,
                           "evidence": evidence})

    # ---------- 业务方法 ----------
    def moderate(self, text):
        """输出严格 JSON 审核结果；解析失败时按 max_attempts 重试。

        成功结果包含 C23 的 evidence_status，以及 attempts/parse_error/degraded；
        重试耗尽后返回带 degraded=True 的 normal fallback，不静默吞错。
        """
        system = (
            "你是校园社群内容审核员, 只输出 JSON, "
            "字段为 label(normal/ad/abuse/privacy), "
            "confidence(0-1), evidence(原文片段)。"
        )
        attempts = 0
        last_error = None
        repair = ""
        network_attempts = 0
        transport_degraded = False
        last_mode = "mock" if self.backend == "mock" else "online"
        fallback_reason = self.backend_fallback

        while attempts < self.max_attempts:
            current_system = system if not repair else f"{system}\n{repair}"
            messages = [
                {"role": "system", "content": current_system},
                # 原始用户文本始终作为审核上下文，不被修复提示替换。
                {"role": "user", "content": text},
            ]
            attempts += 1
            try:
                raw = self.chat(messages)
                network_attempts += self._last_network_attempts
                last_mode = self._last_chat_mode
                if self._last_transport_degraded:
                    transport_degraded = True
                    fallback_reason = self._last_transport_error or fallback_reason
                obj = _parse_json_object(raw)
                error = _validate_object(obj)
                if error is not None:
                    raise ValueError(error)
            except Exception as exc:
                last_error = str(exc) or exc.__class__.__name__
                if attempts < self.max_attempts:
                    repair = f"{REPAIR_PROMPT} 最近错误：{last_error}"
                continue

            label = obj["label"]
            evidence, status = extract_evidence_with_status(text, label)
            return {
                "label": label,
                "confidence": obj["confidence"],
                "evidence": evidence,
                "evidence_status": status,
                "attempts": attempts,
                "parse_error": last_error,
                "degraded": bool(transport_degraded),
                "mode": last_mode,
                "network_attempts": network_attempts,
                "fallback_reason": fallback_reason,
            }

        return {
            "label": "normal",
            "confidence": 0.0,
            "evidence": "",
            "evidence_status": "normal",
            "attempts": attempts,
            "parse_error": last_error,
            "degraded": True,
            "mode": last_mode,
            "network_attempts": network_attempts,
            "fallback_reason": fallback_reason if transport_degraded else "json_parse_failed",
        }

    def explain(self, user_id, item_title, reason):
        """把推荐依据改写成一句面向用户的解释。"""
        raw = self.chat([
            {"role": "system", "content": "你是推荐系统解释生成器, 用一句中文说明推荐理由, "
                                          "不超过 40 字, 不要编造事实。"},
            {"role": "user", "content": f"用户 {user_id} 被推荐《{item_title}》, 依据: {reason}"},
        ], max_tokens=64)
        return raw.strip().strip('"')

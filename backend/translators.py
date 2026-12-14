"""Motores de tradução. Escolha com a variável de ambiente TRANSLATOR=google|ollama|claude."""
from __future__ import annotations

import json
import logging
import os
import re
import time

log = logging.getLogger("tradutor")

SYSTEM = (
    "Você traduz balões de fala de mangá do inglês para o português do Brasil. "
    "Traduza de forma natural e coloquial, como numa boa scanlation brasileira, mantendo o tom "
    "de cada personagem. Seja conciso para caber no balão. Os textos vieram de OCR e podem ter "
    "pequenos erros: corrija pelo contexto. Os itens estão em ordem de leitura e fazem parte da "
    "mesma página, então use os vizinhos como contexto. "
    'Traduza o SENTIDO, não palavra por palavra, como um tradutor profissional de mangá faria. Exemplos: "As I do for you." -> "Assim como eu por você."; "One cannot exist without the other." -> "Um não pode existir sem o outro."; "That\'s what I believe." -> "É nisso que eu acredito."; "I\'m counting on you!" -> "Conto com você!"; "No way!" -> "De jeito nenhum!". Uma fala pode continuar de um balão para o próximo (ex.: "Everything would be fine if..." / "...everyone felt like you."): traduza cada pedaço de forma que a frase faça sentido junta, mantendo as reticências. '
    'Se vier "glossario", use EXATAMENTE aquelas traduções para esses nomes e termos. '
    'Se vier "contexto_anterior", são falas das páginas anteriores do mesmo capítulo, já '
    "traduzidas: use para manter nomes, pronomes, tom e continuidade, mas NÃO as traduza de novo. "
    'Se vier "notas", são informações sobre os personagens (gênero, quem fala com quem): '
    "use para acertar concordância de gênero e número. "
    'Traduza só "textos", que vem numerado: {"1": "...", "2": "..."} (um número por balão). '
    'Responda APENAS com JSON no formato {"traducoes": {"1": "...", "2": "..."}}, '
    "com exatamente os mesmos números: uma tradução por número, sem juntar nem dividir balões."
)


def _payload(texts: list[str], context: dict | None = None) -> str:
    data: dict = {}
    if context:
        if context.get("notes"):
            data["notas"] = context["notes"]
        if context.get("glossary"):
            data["glossario"] = context["glossary"]
        if context.get("previous"):
            data["contexto_anterior"] = [{"en": en, "pt": pt} for en, pt in context["previous"]]
    data["textos"] = {str(i + 1): t for i, t in enumerate(texts)}
    return json.dumps(data, ensure_ascii=False)


def _parse(raw: str, n: int) -> list[str | None]:
    """Lê {"traducoes": {"1": ..., "2": ...}}. Número que faltar vira None (só ele é refeito).
    Aceita também lista, se vier com a quantidade certa."""
    m = re.search(r"\{.*\}", raw, re.S)
    if not m:
        raise ValueError(f"resposta sem JSON: {raw[:200]}")
    out = json.loads(m.group(0)).get("traducoes")
    if isinstance(out, dict):
        norm = {str(k).strip("[] "): v for k, v in out.items()}
        res = [norm.get(str(i + 1)) for i in range(n)]
        res = [str(x).strip() if isinstance(x, (str, int, float)) and str(x).strip() else None for x in res]
        if all(x is None for x in res):
            raise ValueError("nenhuma tradução com os números esperados")
        return res
    if isinstance(out, list) and len(out) == n:
        return [str(x) for x in out]
    raise ValueError(f"esperava {n} traduções numeradas, veio {type(out).__name__} com {len(out or [])}")


class GoogleTranslator:
    """Grátis e sem chave. Manda a página inteira numa requisição só (um balão por linha),
    porque o Google bloqueia quem faz mais de ~5 requisições por segundo."""

    name = "google"
    MAX_CHARS = 4500  # limite do deep-translator é 5000

    def __init__(self):
        from deep_translator import GoogleTranslator as GT

        self.gt = GT(source="en", target="pt")

    def _call(self, text: str) -> str:
        from deep_translator.exceptions import TooManyRequests

        for attempt in range(4):
            try:
                return self.gt.translate(text) or text
            except TooManyRequests:
                wait = 2**attempt
                log.warning("Google limitou as requisições; tentando de novo em %ss", wait)
                time.sleep(wait)
        raise RuntimeError(
            "o Google bloqueou as traduções por excesso de requisições. "
            "Espere alguns minutos ou use TRANSLATOR=ollama."
        )

    def translate(self, texts: list[str], context: dict | None = None) -> list[str]:
        # o Google não usa contexto nem glossário (só os tradutores com LLM usam)
        # agrupa os balões em blocos de até MAX_CHARS, um balão por linha
        chunks, cur = [], []
        for t in texts:
            if cur and len("\n".join(cur + [t])) > self.MAX_CHARS:
                chunks.append(cur)
                cur = []
            cur.append(t)
        if cur:
            chunks.append(cur)

        out = []
        for chunk in chunks:
            result = [r.strip() for r in self._call("\n".join(chunk)).split("\n") if r.strip()]
            if len(result) != len(chunk):
                # o Google juntou/separou linhas: traduz um por um, devagar
                result = []
                for t in chunk:
                    result.append(self._call(t))
                    time.sleep(0.3)
            out.extend(result)
        return out


class OllamaTranslator:
    """LLM local via Ollama (grátis, roda na sua máquina). Ex.: ollama pull qwen2.5:7b"""

    name = "ollama"

    def __init__(self):
        self.model = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")
        self.url = os.getenv("OLLAMA_URL", "http://localhost:11434")
        self.name = f"ollama ({self.model})"

    def translate(self, texts: list[str], context: dict | None = None) -> list[str]:
        import requests

        r = requests.post(
            f"{self.url}/api/chat",
            json={
                "model": self.model,
                "stream": False,
                "format": "json",
                "options": {"temperature": 0.3},
                "messages": [
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": _payload(texts, context)},
                ],
            },
            timeout=300,
        )
        r.raise_for_status()
        return _parse(r.json()["message"]["content"], len(texts))


class ClaudeTranslator:
    """API da Anthropic (pago, melhor qualidade). Precisa de ANTHROPIC_API_KEY."""

    name = "claude"

    def __init__(self):
        import anthropic

        self.client = anthropic.Anthropic()
        self.model = os.getenv("CLAUDE_MODEL", "claude-haiku-5-5")

    def translate(self, texts: list[str], context: dict | None = None) -> list[str]:
        msg = self.client.messages.create(
            model=self.model,
            max_tokens=4096,
            system=SYSTEM,
            messages=[{"role": "user", "content": _payload(texts, context)}],
        )
        raw = "".join(b.text for b in msg.content if b.type == "text")
        return _parse(raw, len(texts))


class WithFallback:
    """Deixa o LLM robusto. Ordem de tentativas:
    1) página inteira (2 tentativas)  2) balão por balão no próprio LLM
    3) Google só para o balão que falhou  4) mantém o texto original.
    Assim um balão problemático nunca derruba a página toda."""

    def __init__(self, primary):
        self.primary = primary
        self.fallback = GoogleTranslator()
        self.name = primary.name

    def translate(self, texts: list[str], context: dict | None = None) -> list[str]:
        out: list[str | None] = [None] * len(texts)
        for attempt in range(2):
            try:
                out = self.primary.translate(texts, context)
                break
            except Exception as e:  # noqa: BLE001
                log.warning("%s falhou na página (tentativa %d): %s", self.name, attempt + 1, e)
        missing = [i for i, x in enumerate(out) if not x]
        if missing and len(missing) < len(texts):
            log.info("%s: refazendo só %d de %d balões", self.name, len(missing), len(texts))
        for i in missing:  # só os balões que faltaram
            t = texts[i]
            try:
                out[i] = self.primary.translate([t], context)[0] or t
            except Exception as e:  # noqa: BLE001
                log.warning("%s falhou no balão %r: %s", self.name, t, e)
                try:
                    out[i] = self.fallback.translate([t])[0]
                except Exception:  # noqa: BLE001
                    out[i] = t
        return [x or t for x, t in zip(out, texts)]


def get_translator():
    name = os.getenv("TRANSLATOR", "google").lower()
    if name == "ollama":
        return WithFallback(OllamaTranslator())
    if name == "claude":
        return WithFallback(ClaudeTranslator())
    return GoogleTranslator()

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import MappingProxyType
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


MODEL_NAME = "google/gemma-4-e4b"
TEMPERATURE = 0.0
REQUEST_TIMEOUT_SECONDS = 45
SERVER_HOST = os.getenv("HOST", "127.0.0.1")
SERVER_PORT = int(os.getenv("PORT", "8000"))
LM_STUDIO_BASE_URL = os.getenv("LM_STUDIO_BASE_URL", "http://localhost:3006/v1")

PROSE_PATTERNS = (
    "aqui tienes",
    "a continuación",
    "explicacion",
    "explanation",
    "here is",
    "sure",
    "saludos",
)

CODE_SIGNATURE_PATTERNS = MappingProxyType(
    {
        "python": (r"\bdef\s+test_", r"\bclass\s+Test", r"\bassert\b"),
        "java": (r"@Test\b", r"\bclass\s+\w*Test\b", r"\bAssertions?\.", r"\bassert\w+\("),
        "javascript": (r"\b(test|it)\s*\(", r"\bexpect\s*\(", r"\bdescribe\s*\("),
        "typescript": (r"\b(test|it)\s*\(", r"\bexpect\s*\(", r"\bdescribe\s*\("),
        "c#": (r"\[(Fact|Test|TestMethod)\]", r"\bAssert\."),
        "csharp": (r"\[(Fact|Test|TestMethod)\]", r"\bAssert\."),
        "go": (r"\bfunc\s+Test\w+\s*\(", r"\*testing\.T"),
        "ruby": (r"\bdef\s+test_", r"\bassert", r"\bRSpec\.describe\b", r"\bdescribe\s+"),
        "php": (r"\bextends\s+TestCase\b", r"\bpublic\s+function\s+test", r"\$this->assert"),
        "kotlin": (r"@Test\b", r"\bfun\s+\w*test\w*\s*\(", r"\bassert\w+\("),
        "swift": (r"\bfunc\s+test\w+\s*\(", r"\bXCTAssert"),
        "rust": (r"#\[test\]", r"\bfn\s+\w*test\w*\s*\(", r"\bassert(_eq|_ne)?!\("),
    }
)


@dataclass(frozen=True)
class UnitTestRequest:
    language: str
    code: str


@dataclass(frozen=True)
class InferenceConfig:
    model: str
    temperature: float
    timeout_seconds: int
    base_url: str


@dataclass(frozen=True)
class InferenceResult:
    content: str
    latency_ms: int


@dataclass(frozen=True)
class ValidationResult:
    valid: bool
    message: str


class ClientInputError(Exception):
    pass


class ModelUnavailableError(Exception):
    pass


class InvalidModelOutputError(Exception):
    pass


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def log_request(language: str, latency_ms: int, status: str) -> None:
    print(f"{utc_timestamp()} | {language or '-'} | {latency_ms} ms | {status}", flush=True)


def json_response(handler: BaseHTTPRequestHandler, status_code: int, payload: dict[str, Any]) -> None:
    body = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
    handler.send_response(status_code)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


def build_success_payload(unit_test_code: str) -> MappingProxyType[str, Any]:
    code_lines = tuple(unit_test_code.splitlines())
    return MappingProxyType(
        {
            "codigo": code_lines,
        }
    )


def parse_request_body(raw_body: bytes) -> UnitTestRequest:
    try:
        payload = json.loads(raw_body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ClientInputError("El body debe ser un JSON válido.") from exc

    if not isinstance(payload, dict):
        raise ClientInputError("El body debe ser un objeto JSON.")

    expected_fields = frozenset({"lenguaje", "codigo"})
    received_fields = frozenset(payload.keys())
    if received_fields != expected_fields:
        raise ClientInputError("El body debe contener exclusivamente los campos 'lenguaje' y 'codigo'.")

    language = payload.get("lenguaje")
    code = payload.get("codigo")
    if not isinstance(language, str) or not language.strip():
        raise ClientInputError("El campo 'lenguaje' no puede estar vacío.")
    if not isinstance(code, str) or not code.strip():
        raise ClientInputError("El campo 'codigo' no puede estar vacío.")

    return UnitTestRequest(language=language.strip(), code=code.strip())


def normalize_language(language: str) -> str:
    return language.strip().lower()


def build_system_prompt(language: str) -> str:
    return (
        "Eres un generador determinista de pruebas unitarias. "
        f"El lenguaje de programación solicitado es {language}. "
        "Debes identificar por tu cuenta la librería de pruebas estándar o más idiomática para ese lenguaje. "
        "Usa esa librería para generar la prueba unitaria. "
        "Devuelve únicamente código fuente ejecutable de la prueba unitaria. "
        "No incluyas explicaciones, saludos, bloques markdown, comentarios fuera del código ni prosa adicional. "
        "Crea pruebas completas y estructuradas para el cuerpo de la función proporcionada."
    )


def build_messages(unit_test_request: UnitTestRequest) -> tuple[MappingProxyType[str, str], MappingProxyType[str, str]]:
    system_message = MappingProxyType(
        {
            "role": "system",
            "content": build_system_prompt(unit_test_request.language),
        }
    )
    user_message = MappingProxyType(
        {
            "role": "user",
            "content": (
                f"Language: {unit_test_request.language}\n"
                "Function code:\n"
                f"{unit_test_request.code}"
            ),
        }
    )
    return system_message, user_message


def call_lm_studio(unit_test_request: UnitTestRequest, config: InferenceConfig) -> InferenceResult:
    system_message, user_message = build_messages(unit_test_request)
    payload = MappingProxyType(
        {
            "model": config.model,
            "temperature": config.temperature,
            "messages": (dict(system_message), dict(user_message)),
        }
    )
    encoded_payload = json.dumps(dict(payload)).encode("utf-8")
    request = Request(
        f"{config.base_url.rstrip('/')}/chat/completions",
        data=encoded_payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    start_time = time.perf_counter()
    try:
        with urlopen(request, timeout=config.timeout_seconds) as response:
            response_body = response.read()
    except (TimeoutError, HTTPError, URLError, OSError) as exc:
        raise ModelUnavailableError("El modelo local no está disponible o excedió el tiempo de espera.") from exc

    latency_ms = int((time.perf_counter() - start_time) * 1000)
    try:
        data = json.loads(response_body.decode("utf-8"))
        content = data["choices"][0]["message"]["content"]
    except (UnicodeDecodeError, json.JSONDecodeError, KeyError, IndexError, TypeError) as exc:
        raise ModelUnavailableError("La respuesta del modelo no tiene el formato esperado.") from exc

    if not isinstance(content, str):
        raise ModelUnavailableError("La respuesta del modelo no contiene código en texto.")

    return InferenceResult(content=content.strip(), latency_ms=latency_ms)


def validate_model_output(language: str, output: str) -> ValidationResult:
    if not output:
        return ValidationResult(False, "El modelo devolvió una respuesta vacía.")

    normalized_output = output.strip().lower()
    if "```" in output:
        return ValidationResult(False, "La respuesta contiene markdown y no únicamente código.")
    if any(pattern in normalized_output for pattern in PROSE_PATTERNS):
        return ValidationResult(False, "La respuesta parece contener prosa adicional.")

    language_patterns = CODE_SIGNATURE_PATTERNS.get(normalize_language(language))
    generic_code_markers = (r"\b(class|def|function|func|public|import|using|package|const|let|var)\b", r"\bassert\w*\b")
    patterns = language_patterns or generic_code_markers
    if not any(re.search(pattern, output, flags=re.IGNORECASE | re.MULTILINE) for pattern in patterns):
        return ValidationResult(False, "La respuesta no parece tener una estructura de prueba unitaria coherente.")

    open_braces = output.count("{")
    close_braces = output.count("}")
    if open_braces != close_braces:
        return ValidationResult(False, "La respuesta contiene llaves desbalanceadas.")

    open_parentheses = output.count("(")
    close_parentheses = output.count(")")
    if open_parentheses != close_parentheses:
        return ValidationResult(False, "La respuesta contiene paréntesis desbalanceados.")

    return ValidationResult(True, "OK")


class IntelligentProxyHandler(BaseHTTPRequestHandler):
    server_version = "IntelligentProxy/1.0"

    def do_POST(self) -> None:
        language = "-"
        latency_ms = 0
        try:
            if self.path != "/unit-test":
                raise ClientInputError("Ruta no soportada. Use POST /unit-test.")

            content_type = self.headers.get("Content-Type", "")
            if "application/json" not in content_type.lower():
                raise ClientInputError("La petición debe usar Content-Type: application/json.")

            content_length = int(self.headers.get("Content-Length", "0"))
            if content_length <= 0:
                raise ClientInputError("El body no puede estar vacío.")

            unit_test_request = parse_request_body(self.rfile.read(content_length))
            language = unit_test_request.language
            config = InferenceConfig(
                model=MODEL_NAME,
                temperature=TEMPERATURE,
                timeout_seconds=REQUEST_TIMEOUT_SECONDS,
                base_url=LM_STUDIO_BASE_URL,
            )
            inference_result = call_lm_studio(unit_test_request, config)
            latency_ms = inference_result.latency_ms
            validation = validate_model_output(unit_test_request.language, inference_result.content)
            if not validation.valid:
                raise InvalidModelOutputError(validation.message)

            log_request(language, latency_ms, "Éxito")
            json_response(self, 200, dict(build_success_payload(inference_result.content)))

        except ClientInputError as exc:
            log_request(language, latency_ms, "Fallo")
            json_response(self, 400, {"error": {"tipo": "entrada_invalida", "mensaje": str(exc)}})
        except InvalidModelOutputError as exc:
            log_request(language, latency_ms, "Fallo")
            json_response(self, 502, {"error": {"tipo": "salida_invalida", "mensaje": str(exc)}})
        except ModelUnavailableError as exc:
            log_request(language, latency_ms, "Fallo")
            json_response(self, 500, {"error": {"tipo": "modelo_no_disponible", "mensaje": str(exc)}})
        except Exception:
            log_request(language, latency_ms, "Fallo")
            json_response(
                self,
                500,
                {"error": {"tipo": "error_interno", "mensaje": "Ocurrió un error interno inesperado."}},
            )

    def do_GET(self) -> None:
        log_request("-", 0, "Fallo")
        json_response(self, 405, {"error": {"tipo": "metodo_no_permitido", "mensaje": "Use POST /unit-test."}})

    def log_message(self, format: str, *args: Any) -> None:
        return


def run_server() -> None:
    address = (SERVER_HOST, SERVER_PORT)
    server = ThreadingHTTPServer(address, IntelligentProxyHandler)
    print(f"Servidor iniciado en http://{SERVER_HOST}:{SERVER_PORT}", flush=True)
    print(f"LM Studio endpoint: {LM_STUDIO_BASE_URL.rstrip('/')}/chat/completions", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    run_server()

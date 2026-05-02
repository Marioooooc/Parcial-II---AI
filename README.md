# Proxy Inteligente para Generación de Pruebas Unitarias

Aplicación Python que recibe una función cruda en JSON, consulta un modelo local en LM Studio y devuelve únicamente el código de una prueba unitaria.

## Requisitos

- Python 3.10 o superior.
- LM Studio ejecutando un servidor OpenAI-compatible.
- Modelo cargado: `google/gemma-4-e4b`.

## Configuración

Por defecto, la aplicación usa:

- Servidor local: `http://127.0.0.1:8000`
- LM Studio: `http://localhost:3006/v1`
- Modelo: `google/gemma-4-e4b`
- Temperatura: `0.0`

Si LM Studio está en otro puerto:

```bash
export LM_STUDIO_BASE_URL="http://localhost:PUERTO/v1"
```

También puede cambiarse el puerto del backend:

```bash
export PORT="8000"
```

## Ejecutar

```bash
python3 app.py
```

## Endpoint

`POST /unit-test`

La petición debe ser exclusivamente JSON y contener solo estos campos:

```json
{
  "lenguaje": "Python",
  "codigo": "def suma(a, b):\n    return a + b"
}
```

Ejemplo:

```bash
curl -X POST http://127.0.0.1:8000/unit-test \
  -H "Content-Type: application/json" \
  -d '{"lenguaje":"Python","codigo":"def suma(a, b):\n    return a + b"}'
```

Respuesta exitosa:

```json
{
  "codigo_pruebas_lineas": [
    "def test_suma():",
    "    assert suma(2, 3) == 5"
  ]
}
```

`codigo_pruebas_lineas` muestra el código separado por líneas para que sea más legible en Thunder Client.

## Errores

Entrada inválida:

```json
{
  "error": {
    "tipo": "entrada_invalida",
    "mensaje": "El campo 'codigo' no puede estar vacío."
  }
}
```

Modelo no disponible o timeout:

```json
{
  "error": {
    "tipo": "modelo_no_disponible",
    "mensaje": "El modelo local no está disponible o excedió el tiempo de espera."
  }
}
```

## Log en consola

Cada petición imprime:

```text
Timestamp | Lenguaje | Latencia de inferencia (ms) | Status
```

Ejemplo:

```text
2026-05-02T18:20:00.000+00:00 | Python | 850 ms | Éxito
```

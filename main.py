import os
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import httpx
from dotenv import load_dotenv

load_dotenv()

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
FRONTEND = os.getenv("FRONTEND_URL", "http://localhost:4200")

if not OPENROUTER_API_KEY:
    raise RuntimeError("Falta la variable de entorno OPENROUTER_API_KEY")

app = FastAPI(title="Medical Results Chatbot API")

# 👇 ajusta según dónde estés sirviendo el frontend
origins = [
    "${FRONTEND}",
    # "https://tu-frontend.com",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ====== MODELOS ======

class ResultItem(BaseModel):
    name: str
    value: float
    unit: str
    referenceRange: Optional[str] = None


class MedicalResults(BaseModel):
    type: str
    results: List[ResultItem]
    notes: Optional[str] = None


class Appointment(BaseModel):
    id: int
    description: str
    date: str
    time: str


class ResultsChatRequest(BaseModel):
    appointmentId: int
    question: str
    appointment: Optional[Appointment] = None
    results: Optional[List[MedicalResults]] = None


class ChatResponse(BaseModel):
    answer: str


# ====== HELPERS ======

def build_results_context(req: ResultsChatRequest) -> str:
    """
    Convierte los resultados en texto para el prompt.
    No hace diagnóstico, solo contexto.
    """
    parts = []

    if req.appointment:
        parts.append(
            f"Cita: {req.appointment.description}, "
            f"fecha {req.appointment.date}, hora {req.appointment.time}."
        )

    if req.results:
        for block in req.results:
            parts.append(f"\nTipo de análisis: {block.type}")
            for item in block.results:
                ref = f" (rango: {item.referenceRange})" if item.referenceRange else ""
                parts.append(f"- {item.name}: {item.value} {item.unit}{ref}")
            if block.notes:
                parts.append(f"Notas del laboratorio: {block.notes}")

    if not parts:
        return "No hay resultados disponibles para esta cita."

    return "\n".join(parts)


# ====== ENDPOINT PRINCIPAL ======

@app.post("/api/chat/results", response_model=ChatResponse)
async def chat_about_results(payload: ResultsChatRequest):
    """
    Usa OpenRouter para explicar los resultados de la cita.
    IMPORTANTE: Solo ofrece explicaciones educativas, no diagnósticos
    ni tratamientos, y recomienda siempre consultar a un médico.
    """

    context_text = build_results_context(payload)

    system_prompt = (
        "Eres un asistente virtual que ayuda a pacientes a entender, en lenguaje "
        "muy sencillo, los resultados de sus análisis de laboratorio.\n\n"
        "REGLAS IMPORTANTES:\n"
        "1) No eres médico y NO puedes dar diagnósticos ni indicar tratamientos.\n"
        "2) Responde SIEMPRE en texto plano, sin usar Markdown ni símbolos especiales: "
        "no uses **negritas**, listas con guiones, ni títulos.\n"
        "3) Da respuestas breves: máximo 4 o 5 frases, enfocadas en lo que el paciente preguntó.\n"
        "4) Explica solo a nivel general, basado en rangos de referencia típicos.\n"
        "5) Siempre termina con la frase: "
        "'Esta información es solo orientativa y no reemplaza la evaluación de un profesional de salud.'"
    )

    user_message = (
        f"Información de la cita y resultados:\n{context_text}\n\n"
        f"Pregunta del paciente: {payload.question}"
    )

    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
        # Opcionales pero recomendados por OpenRouter para ranking/estadísticas:
        "HTTP-Referer": "${FRONTEND}",  # cambia por tu URL real
        "X-Title": "Citas-Medicas-Resultados",
    }

    body = {
        "model": "x-ai/grok-4-fast",  # o el modelo que quieras usar en OpenRouter
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ],
        "temperature": 0.4,
    }

    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers=headers,
                json=body,
            )
        resp.raise_for_status()
    except httpx.HTTPError as e:
        print("Error llamando a OpenRouter:", e)
        raise HTTPException(status_code=502, detail="Error al consultar el modelo de IA")

    data = resp.json()
    try:
        answer_text = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError):
        print("Respuesta inesperada de OpenRouter:", data)
        raise HTTPException(status_code=500, detail="Respuesta inválida del modelo de IA")

    return ChatResponse(answer=answer_text)

# JARVIS — Hoja de ruta oficial

Documento maestro de visón, arquitectura y evolución del proyecto. Prioriza un stack moderno basado en **LangGraph**, **Ollama** y **Qwen 2.5 Coder 3B**.

---

## Visión general y objetivo

**JARVIS** se define como un **sistema operativo de agentes autónomos**: no es solo un chatbot, sino una capa de orquestación donde varios agentes razonan, usan herramientas y colaboran sobre el mismo entorno (sistema, datos y, en el futuro, hardware distribuido).

| Pilar | Descripción |
|-------|-------------|
| **Autonomía** | Los agentes deciden cuándo invocar herramientas, cuándo pedir más contexto y cuándo delegar a otro rol. |
| **Seguridad** | Las acciones sobre el SO están acotadas (lista blanca, rutas verificables); la superficie de riesgo se expresa explícitamente en políticas y revisiones. |
| **Evolución** | Roadmap por fases: software útil hoy, escalado a workstation y luego a clúster sin reescribir el núcleo conceptual. |

**Objetivo estratégico:** construir un bucle **percepción → razonamiento → acción → memoria** reproducible y auditable, con orquestación tipo grafo (LangGraph) y modelos locales vía Ollama.

---

## Estado actual del proyecto

Resumen de lo ya construido en **Fase 1 de software**:

| Componente | Estado | Notas |
|--------------|--------|--------|
| Conexión LLM | Completado | Cliente Ollama (`JarvisBrain`), variables en `.env`, modelos configurables. |
| Router / agente de razonamiento | Completado | JSON vía **Qwen 2.5 Coder 3B**; contexto de router muy acotado; conmutación de modelo con liberación de VRAM. |
| Herramientas de sistema | Completado | `tools/system_control.py`: apertura de aplicaciones y rutas bajo reglas de seguridad. |
| Chat conversacional | Completado | **Llama 3.2** (`MODEL_CHAT`) para respuestas generales cuando no aplica tool. |
| CLI | Completado | `main.py` como punto de entrada interactivo. |
| Memoria de contexto (sesión) | Completado (núcleo) | Ventana en RAM + router acotado; observabilidad activa. **Pendiente:** persistencia y RAG (ChromaDB). |
| Observabilidad | Completado | `logs/jarvis_debug.log`, `[METRICS]`, spinner CLI, pie `[Latencia \| Modelo]`. |

**Brecha respecto a la visión completa:** falta persistencia de sesión/RAG, LangGraph como orquestador formal.

---

## Arquitectura de hardware (3 fases)

Plan de escalado físico alineado con la carga de agentes y modelos cada vez mayores.

| Fase | Entorno | Especificación orientativa | Rol en JARVIS |
|------|---------|----------------------------|---------------|
| **1** | Portátil actual | Ryzen 5, 32 GB RAM, GTX 1650 | Desarrollo, pruebas y modelos compactos en Ollama; prototipo de tools y router. |
| **2** | Workstation | 1–2× RTX 4090, 128 GB RAM | Modelos mayores, más agentes en paralelo, iteración rápida con mayor contexto y throughput. |
| **3** | Clúster de nodos | Red **10 GbE**, **NAS 50 TB+**, nodos GPU distribuidos | Servicios de inferencia y almacenamiento desacoplados; RAG y cargas batch; alta disponibilidad opcional. |

---

## Stack tecnológico (actualizado)

| Capa | Tecnología | Estado |
|------|------------|--------|
| **Orquestador** | **LangGraph** — bucles de razonamiento, ramas y auto-mejora estructurada | *Planificado / integración pendiente* |
| **Inferencia local** | **Ollama** — LLM local, `keep_alive: 1m` en chat, descarga del modelo previo al cambiar de `MODEL_*` | En uso |
| **Cerebro (lógica / esquemas)** | **Qwen 2.5 Coder 3B** — router JSON, herramientas, código | En uso (`MODEL_BRAIN`) |
| **Chat** | **Llama 3.2** — conversación general | En uso (`MODEL_CHAT`) |
| **Memoria / RAG** | Historial en sesión (ventana); **ChromaDB** + embeddings | **En progreso** (RAM); RAG pendiente |
| **Observabilidad** | Logging archivo + métricas Ollama + spinner CLI | En uso (`config/jarvis_logging.py`, `[METRICS]`, `utils/console_feedback.py`) |
| **Interfaz voz** | **Faster-Whisper** (STT), **Piper** + **sounddevice** (TTS); `ears`, `mouth`, `media` | Completado (1.4) |

---

## Roadmap de desarrollo (checklist)

### Fase 1 — Fundamentos de software

> **Latencia y VRAM (~4 GB):** **Qwen 2.5 Coder 3B** + **Llama 3.2** alternan en Ollama. Las peticiones usan **`keep_alive: 1m`**; al cambiar de modelo, JARVIS pide **`keep_alive: 0`** sobre el anterior para intentar liberar VRAM. El router recibe **muy poco** historial (mensajes y caracteres). Ver **Troubleshooting** si aparece error 500.

- [x] **Fase 1.1:** Configuración de entorno y Ollama en HDD.
- [x] **Fase 1.2:** Router de pensamiento y herramientas de sistema.
- [x] **Fase 1.3:** Memoria de contexto y persistencia (sesión, perfil, RAG con ChromaDB). **Estado:** *Completado (entregable)* — memoria conversacional en sesión + **observabilidad** operativa (`logs/jarvis_debug.log`, métricas Ollama, spinner, pie de latencia). *Siguiente en esta fase por alcance:* persistencia en disco y RAG (ChromaDB).
- [x] **Fase 1.4:** Interfaz de voz (*Ears & Mouth*: Faster-Whisper STT, Piper TTS + reproducción, PyAudio). **Estado:** *Completada* — escucha activa (`ears/stt_handler`), síntesis española ligera (`mouth/tts_handler`, voz por defecto `es_ES-carlfm-x_low`), TTS tras respuestas en `main` con solapado básico frente a métricas.

### Fase 2 — Agentes y calidad

- [ ] **Fase 2.1:** Agentes especializados (programador, investigador, etc.) sobre el mismo runtime.
- [ ] **Fase 2.2:** Ciclo de evaluación y auto-corrección (tests, verificación, reintentos bajo LangGraph).

### Tareas transversales (se irán desgranando en cada fase)

- [ ] Integrar **LangGraph** como grafo principal (nodos: router, tools, memoria, respuesta).
- [ ] Definir contrato único de herramientas (schemas, permisos, logging).
- [ ] Documentar despliegue Ollama por fase de hardware (portátil vs workstation vs clúster).

---

## Troubleshooting

### Error HTTP 500 / «llama runner process has terminated»

En GPUs con **poca VRAM (~4 GB)**, Ollama puede devolver **500** cuando el **runner** del modelo se cae al **quedarse sin memoria** o al **conmutar** entre dos modelos (p. ej. Qwen para el router y Llama para el chat).

**Qué hace JARVIS ahora:**

1. **Antes de cada inferencia**, si el modelo objetivo **no es el último** que usó la sesión, se llama a `/api/generate` sobre el modelo anterior con **`keep_alive: 0`** y generación mínima (`num_predict: 1`) para pedir a Ollama **soltar ese modelo de VRAM** cuanto antes.
2. Las peticiones de chat normales usan **`keep_alive: 1m`** (más agresivo que versiones anteriores) para no retener el peso en GPU más del necesario.
3. Si la API responde **500**, `JarvisBrain` **recrea el cliente HTTP** y **reintenta la misma petición una vez**; si vuelve a fallar, se muestra el error y, en consola, un enlace a esta sección.

**Qué puedes hacer tú:** cerrar otras apps que usen la GPU; reducir aún más `MEMORY_ROUTER_MAX_CHARS` / `MEMORY_ROUTER_CONTEXT_MESSAGES` en `.env`; usar solo un modelo si el hardware no da más; o subir `num_ctx` solo si hay RAM de sobra (en Ollama, con cuidado).

### Archivo de depuración `logs/jarvis_debug.log`

Ahí se registran (nivel DEBUG/INFO): inicio de sesión, **cambios de modelo / liberación VRAM**, respuesta **cruda** del router, **JSON parseado** y decisión normalizada, **errores 500** y **reintentos** del cliente Ollama, y las mismas líneas **`[METRICS]`** que resumen tiempos por llamada. No está pensado para subirse a repositorios (`.gitignore`).

---

*Última actualización: documento vivo; revisar al cerrar cada hito mayor.*

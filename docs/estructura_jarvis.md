# JARVIS — Hoja de ruta oficial

Documento maestro de visón, arquitectura y evolución del proyecto. Prioriza un stack moderno basado en **LangGraph**, **Ollama** y **Qwen 2.5 Coder**.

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
| Router / agente de razonamiento | Completado | Clasificación de intención (**acción** vs **conversación**) con salida JSON estructurada usando **Qwen 2.5 Coder** (`MODEL_BRAIN`). |
| Herramientas de sistema | Completado | `tools/system_control.py`: apertura de aplicaciones y rutas bajo reglas de seguridad. |
| Chat conversacional | Completado | **Llama 3.2** (`MODEL_CHAT`) para respuestas generales cuando no aplica tool. |
| CLI | Completado | `main.py` como punto de entrada interactivo. |

**Brecha respecto a la visión completa:** aún no hay memoria persistente/RAG, ni LangGraph como orquestador formal, ni canal de voz (Whisper / Piper).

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
| **Inferencia local** | **Ollama** — servidor LLM en red local (`OLLAMA_BASE_URL`) | En uso |
| **Cerebro (lógica / esquemas)** | **Qwen 2.5 Coder** — router JSON, herramientas, código | En uso (`MODEL_BRAIN`) |
| **Chat** | **Llama 3.2** — conversación general | En uso (`MODEL_CHAT`) |
| **Memoria / RAG** | **ChromaDB** + pipeline de embeddings | Pendiente |
| **Interfaz voz** | **Whisper** (entrada) + **Piper** (síntesis) | Pendiente |

---

## Roadmap de desarrollo (checklist)

### Fase 1 — Fundamentos de software

- [x] **Fase 1.1:** Configuración de entorno y Ollama en HDD.
- [x] **Fase 1.2:** Router de pensamiento y herramientas de sistema.
- [ ] **Fase 1.3:** Memoria de contexto y persistencia (sesión, perfil, RAG con ChromaDB).
- [ ] **Fase 1.4:** Interfaz de voz (*Ears & Mouth*: Whisper + Piper).

### Fase 2 — Agentes y calidad

- [ ] **Fase 2.1:** Agentes especializados (programador, investigador, etc.) sobre el mismo runtime.
- [ ] **Fase 2.2:** Ciclo de evaluación y auto-corrección (tests, verificación, reintentos bajo LangGraph).

### Tareas transversales (se irán desgranando en cada fase)

- [ ] Integrar **LangGraph** como grafo principal (nodos: router, tools, memoria, respuesta).
- [ ] Definir contrato único de herramientas (schemas, permisos, logging).
- [ ] Documentar despliegue Ollama por fase de hardware (portátil vs workstation vs clúster).

---

*Última actualización: documento vivo; revisar al cerrar cada hito mayor.*

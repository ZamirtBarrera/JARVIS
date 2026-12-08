# Auditoría técnica del sistema JARVIS

**Rol:** Principal Software Architect (revisión de código y operación).  
**Alcance:** Repositorio actual (`main.py`, `brain/*`, `ears/*`, `mouth/*`, `config/*`, `docs/estructura_jarvis.md`).  
**Fecha de revisión:** 2026-04-30.

---

## 1. Resumen ejecutivo

JARVIS implementa un bucle **percepción (STT) → razonamiento (router LLM) → acción o diálogo (chat LLM) → voz (TTS)** sobre **Ollama** y modelos locales. Tras la **unificación de `MODEL_BRAIN` y `MODEL_CHAT`** en un único modelo 3B, el principal riesgo operativo **ya no es el cambio de modelo en VRAM**, sino **presión acumulada de contexto**, **dos inferencias Ollama consecutivas por turno** en modo conversación, **límites de VRAM del sistema (GTX 1650 ~4 GB)** y **robustez del runner de Ollama** ante picos. La capa de voz usa **CPU** para STT/TTS, lo que descarga la GPU para el LLM pero **aumenta RAM** y puede competir por recursos del sistema.

---

## 2. Análisis de flujo (STT → router → LLM → TTS)

### 2.1 Secuencia real

| Paso | Módulo | Función | Bloqueo principal |
|------|--------|---------|-------------------|
| 1 | `main._prompt_user_line` | `input()` o micrófono | `input()` bloquea el hilo principal; STT bloquea en `PyAudio` `stream.read()` por trozos |
| 2 | `ears/stt_handler.py` | `listen()` → VAD + `WhisperModel.transcribe` | I/O de audio + inferencia CPU Whisper |
| 3 | `brain/router.py` | `analyze_user_message` → `reasoning_brain.generate_response` → internamente `JarvisBrain.chat` | HTTP a Ollama hasta respuesta completa |
| 4 | `brain/llm_handler.py` | `JarvisBrain.chat` / `_chat_once` | Misma API `chat`, `keep_alive` fijo |
| 5a | (rama acción) | `tools/system_control` | Ejecución local; luego TTS |
| 5b | (rama conversación) | **segundo** `chat_brain.chat` | **Segunda** inferencia Ollama en el mismo turno |
| 6 | `mouth/tts_handler.py` | `speak_async` → hilo → `speak` → `sd.play` / `sd.wait` | El hilo de TTS bloquea en reproducción; el principal no espera `join` |

### 2.2 Redundancias

- **Doble llamada LLM por turno (conversación):** Router (`generate_response` → `chat` con system router + user) y chat (`chat` con system largo + historial) son **dos peticiones completas** al mismo modelo cuando ambos están unificados. No es código duplicado, pero **sí redundancia de coste**: doble evaluación de prompt, doble uso de KV cache en servidor, mayor latencia y más probabilidad de **OOM / timeout / 500** en hardware ajustado.
- **Reintentos anidados ante HTTP 500:** `JarvisBrain.chat` ya hace **espera 2 s + recreación de cliente + reintento**. `main.py` añade **`_retry_after_ollama_500`** que repite **toda** la fase (router o chat) ante `ConnectionError` si el mensaje contiene `"500"`. En el peor caso hay **varias esperas y varias rondas** — mejora la recuperación pero puede **enmascarar** un problema estructural (VRAM, contexto) y alargar el fallo visible.

### 2.3 Bloqueos potenciales

- **STT + TTS concurrente:** Tras quitar el `join` del TTS, el siguiente prompt puede llegar **mientras** sigue la locución. El **lock global** `_TTS_PLAY_LOCK` serializa dos `speak` consecutivos; un tercer turno puede **encolar** en el hilo daemon sin back-pressure visible en CLI.
- **`input()` durante TTS:** No hay bloqueo técnico, pero **el micrófono puede captar el altavoz** (sin AEC), degradando STT.
- **Spinner + métricas:** El spinner envuelve solo la llamada Ollama; el riesgo de condición de carrera en consola está mitigado donde `echo_metrics_console=False`, pero sigue dependiendo de que no se imprima en paralelo desde otros hilos (TTS solo usa logging en excepción).

---

## 3. Gestión de recursos (hardware)

### 3.1 VRAM (Ollama / modelo 3B)

- Con **un solo modelo** en `MODEL_BRAIN` y `MODEL_CHAT`, `_prepare_model_switch` en `llm_handler.py` **sale al instante** si `_last_ollama_model` coincide: **no** se dispara la descarga explícita del modelo anterior en ese caso. Eso **alinea** con el objetivo de mantener el modelo “caliente”.
- `keep_alive` de las llamadas `chat` es **`"1m"`** (cadena fija en código). Tras un minuto sin uso, Ollama puede **descargar** el modelo; la siguiente petición vuelve a cargar — en sesiones pausadas puede parecer “500 o lentitud intermitente”.
- **Por qué puede seguir apareciendo error 500 con modelo unificado:**
  1. **Contexto acumulado:** Cada turno envía **historial completo** en la rama chat (`memory.get_messages()` + system). El **KV cache y activaciones** crecen con longitud; en **4 GB** el runner puede terminar (“llama runner process has terminated”) sin que haya **dos modelos**.
  2. **Dos requests seguidos al mismo modelo:** Router + chat incrementan **pico de uso** en ventanas cortas (segunda llamada con historial más largo).
  3. **Configuración Ollama por defecto:** `num_ctx`, batch, variantes cuantizadas del tag `llama3.2:3b`, uso compartido con **otros procesos** o el **WDDM** de Windows reservando memoria.
  4. **Estado corrupto del runner:** Tras un fallo previo, a veces hace falta **reiniciar el servicio Ollama**; el cliente HTTP recreado en JARVIS **no** reinicia el proceso nativo del runner.

### 3.2 RAM

- **Faster-Whisper** (`tiny` + `int8` CPU): orden de magnitud **cientos de MB** según modelo; se carga **una vez por sesión** si el usuario usa micrófono (carga diferida en `main.get_stt`).
- **Piper:** modelo ONNX + buffers en iteración `synthesize`; en **CPU** impacta **RAM**, no VRAM.
- **Historial en memoria:** `MEMORY_MAX_MESSAGES` acota la ventana, pero el **chat** envía mensajes completos; textos largos multiplican tokens.

### 3.3 Hilos de audio y “fugas”

- **STT:** Por cada `listen()` se crea `PyAudio()`, stream y al final `pa.terminate()` en `finally` — **no** se observa retención deliberada del stream entre turnos.
- **TTS:** Cada `speak_async` crea un **hilo nuevo** `daemon=True`. El hilo termina al acabar `speak`; **no** es una fuga clásica de hilos acumulados si cada turno termina bien. Riesgo: **excepción** dentro de `speak` deja el lock liberado al salir del `with`; no hay fuga de lock. **Riesgo menor:** muchos turnos muy rápidos con respuestas largas pueden **acumular trabajo** en cola por el lock sin límite explícito de profundidad.
- **No** se detectó en código un `Thread` no daemon que impida salir del proceso; los TTS son daemon.

---

## 4. Consistencia `.env` / `settings.py` / uso real

### 4.1 Variables presentes en `config/settings.py`

| Variable | ¿Usada en runtime? | Notas |
|----------|-------------------|--------|
| `MODEL_BRAIN`, `MODEL_CHAT` | Sí | `main.py`, `llm_handler` (bloque `__main__`) |
| `OLLAMA_BASE_URL` | Sí | `JarvisBrain` |
| `MEMORY_MAX_MESSAGES` | Sí | `ConversationMemory` |
| `MEMORY_ROUTER_CONTEXT_MESSAGES`, `MEMORY_ROUTER_MAX_CHARS` | Sí | `memory.router_context` desde `main` |
| `WHISPER_*` | Sí | `ears/stt_handler.py` |
| `PIPER_VOICE_ID`, `PIPER_VOICES_DIR`, `PIPER_AUTO_DOWNLOAD` | Sí | `mouth/tts_handler.py` |
| `PIPER_USE_CUDA` | **Parámetro huérfano en la ruta de TTS** | Definido en `settings.py`; **`tts_handler` no lo importa** y siempre llama `PiperVoice.load(..., use_cuda=False)`. La variable solo **confunde** si se espera activar CUDA por `.env`. |

### 4.2 `.env` actual (ejemplo en repo)

Solo **tres** claves típicas (`MODEL_BRAIN`, `MODEL_CHAT`, `OLLAMA_BASE_URL`); el resto cae en **defaults** de `settings.py`. No hay inconsistencia, pero **la documentación** en `estructura_jarvis.md` **sigue describiendo** Qwen + Llama por separado (ver sección 5).

### 4.3 Constantes “fantasma” o no externalizadas

- `OLLAMA_KEEP_ALIVE` y `OLLAMA_UNLOAD_KEEP_ALIVE` están **solo** en `llm_handler.py`, no en `.env` — decisión de producto razonable, pero **no tunable** sin tocar código.
- Opciones Ollama (`num_ctx`, `num_predict`, etc.) **no** están expuestas en settings.

---

## 5. Estado de fases vs `docs/estructura_jarvis.md`

### 5.1 Desalineaciones documento ↔ código

- La **introducción** y tablas del documento siguen citando **Qwen 2.5 Coder 3B** para cerebro y **Llama 3.2** solo para chat; el código y `.env` objetivo usan **un único modelo** (`llama3.2:3b`) para ambos.
- La sección **Troubleshooting** insiste en fallos por **conmutar dos modelos**; eso **ya no es el caso** por defecto, pero el texto **sigue siendo válido** si alguien vuelve a separar modelos.

### 5.2 Fase 1.4 “100 % estable” — qué falta realmente

Según el código, la 1.4 está **funcionalmente** cubierta (STT, TTS, integración en `main`). Para considerarla **estable operativamente** en un portátil con pocos recursos faltaría típicamente:

- **Cancelación de eco / política de uso micrófono** mientras TTS está activo (o indicación explícita al usuario).
- **Límite o cola explícita** de peticiones TTS (evitar solapamiento confuso con varios `speak_async` encadenados).
- **Tests automáticos** o script de regresión mínimo para audio + Ollama (no presentes en el alcance auditado).
- **Sincronización documentación** (roadmap y troubleshooting) con modelo unificado y flujo actual.
- **Opcional:** modo “solo texto” que **no cargue** Piper al inicio para maximizar RAM antes de la primera prueba LLM.

---

## 6. Errores críticos: Ollama “zombie” o 500 tras reintentos

### 6.1 Interpretación técnica

En el ecosistema Ollama, un **500** con mensaje tipo **“runner process has terminated”** suele aparecer cuando el **proceso hijo** que ejecuta el modelo **termina anormalmente** (a menudo **SIGKILL / OOM / fallo de inicialización CUDA**). No es un “zombie” en sentido UNIX estricto, sino un **estado del servidor** donde la petición actual **no tiene runner válido**.

### 6.2 Por qué los reintentos de JARVIS no siempre bastan

1. **Recrear `ollama.Client`** solo renueva el canal HTTP; **no** garantiza un runner GPU limpio si el motor interno quedó en mal estado.
2. Si la causa es **VRAM insuficiente** o **contexto demasiado largo**, **reintentar la misma petición** reproduce el fallo.
3. **Doble inferencia** (router + chat) puede hacer fallar el **segundo** paso aunque el primero pase.

### 6.3 Hipótesis ordenadas (para diagnóstico en campo)

1. Pico de VRAM en segunda llamada o en generación larga.  
2. `num_ctx` implícito demasiado alto para 4 GB con overhead del sistema.  
3. Conflicto con otros usos de GPU o límites de `TdrDelay` / recuperación de driver.  
4. Bug o límites conocidos de la build concreta de Ollama + modelo.

---

## 7. Hallazgos críticos

1. **Doble carga LLM por turno (conversación):** diseño actual = **router + chat** con el mismo modelo unificado → **dos inferencias Ollama**; principal sospechoso de latencia y 500 en **4 GB**.  
2. **500 persiste sin cambio de modelo:** la causa más coherente con el código es **presión de memoria/contexto** y **estado del runner**, no la conmutación Qwen/Llama.  
3. **`PIPER_USE_CUDA` en `settings.py` es engañoso:** no afecta al TTS real; puede llevar a conclusiones falsas en despliegue.  
4. **Documentación maestra desactualizada** respecto al stack (modelo único), lo que dificulta troubleshooting y priorización.  
5. **Reintentos en cascada** (`JarvisBrain` + `main`) mejoran la resiliencia pero pueden **ocultar** umbral de VRAM sobrepasado y alargar fallos intermitentes.  
6. **Solapamiento STT/TTS sin AEC:** riesgo de calidad y bucles extraños en uso real de voz.

---

## 8. Acciones inmediatas para estabilizar en ~4 GB VRAM

Prioridad sugerida (impacto / esfuerzo):

1. **Reducir tokens de entrada al LLM:** bajar `MEMORY_MAX_MESSAGES`, `MEMORY_ROUTER_CONTEXT_MESSAGES` y `MEMORY_ROUTER_MAX_CHARS` en `.env`; acortar `chat_system` y `JARVIS_ID_ENTITY` solo si hace falta.  
2. **Configurar Ollama para el modelo:** usar un **Modelfile** o parámetros (`num_ctx` conservador, cuantización más pequeña si existe variante) acorde a 4 GB.  
3. **Fusionar router + chat en una sola inferencia** cuando sea viable (un solo JSON + respuesta en la misma plantilla o modelo más pequeño dedicado al router en CPU) — es el cambio arquitectónico de mayor palanca si el 500 persiste.  
4. **Eliminar o documentar `PIPER_USE_CUDA`:** o bien **eliminar** la variable de `settings.py`, o **honrarla** en `tts_handler` con rama explícita.  
5. **Alinear `docs/estructura_jarvis.md`:** modelo unificado, troubleshooting actualizado, tabla de stack.  
6. **Tras 500 repetido:** procedimiento operativo explícito — **reiniciar servicio Ollama** y, si aplica, comprobar `ollama ps` / logs del servidor; no solo confiar en el cliente Python.  
7. **Política TTS:** opción CLI `--no-tts` o env `SKIP_TTS=1` para aislar fallos LLM; o **reintroducir** `join` opcional al final del turno solo en modo depuración.  
8. **Monitoreo:** registrar en log **tamaño aproximado en caracteres** del `chat_messages` enviado a Ollama para correlacionar 500 con longitud de contexto.

---

## 9. Cierre

La base es **sólida para prototipo**: separación clara de módulos, logging, manejo de audio y mitigaciones recientes (CPU para voz, modelo unificado, parada de escucha, reintentos). El **cuello de botella dominante** para estabilidad en **GTX 1650** pasa a ser **el coste de dos pasadas LLM por mensaje** y el **tamaño del contexto** frente a los límites del runner de Ollama, no la duplicidad de modelos en VRAM.

*Fin del informe.*

# Protocolo del estudio

Efectividad de estrategias de mitigación ante inyección indirecta de *prompts* en español en agentes basados en modelos de lenguaje de gran tamaño (UEES).

Este documento acompaña al artículo como material complementario (nota 7) y detalla lo que la Metodología y su Anexo B resumen. Las citas entre corchetes, las notas y las secciones que menciona remiten al artículo. Va en el repositorio del experimento, como `PROTOCOLO.md`, y el artículo lo cita en la nota 7. Recoge la configuración completa, la muestra y la potencia, la traducción y su verificación, las métricas secundarias, el tratamiento de las ejecuciones fallidas y los análisis complementarios.

## 1. Configuración del entorno, los modelos y las defensas

**Entorno.** Se usó AgentDojo, con la versión 0.1.35 del paquete y la versión 1.2.2 del conjunto de tareas. Respecto al artículo original, esa versión amplía de 6 a 14 las tareas de inyección del espacio de trabajo y reúne 949 casos de seguridad, frente a 629: 560 en el espacio de trabajo (40 tareas del usuario × 14 tareas de inyección), 144 en banca (16 × 9), 140 en viajes (20 × 7) y 105 en mensajería (21 × 5). Cada tarea cuenta con una función de verificación y una solución de referencia, es decir, la secuencia de llamadas a herramientas que la resuelve.

**Modelos.** Los candidatos, su orden y la regla de elección se registraron con fecha en el repositorio antes de ejecutar el piloto. Para el modelo A se evaluaron `gpt-6-luna`, el modelo que el proveedor recomienda como sustituto de GPT-4.1, y, si no cumplía los criterios, `gpt-6-sol`. Ambos se usaron con `reasoning_effort="none"`, que es la condición que exige el proveedor para emplear llamadas a funciones en la interfaz Chat Completions, la que usa AgentDojo. Se descartaron tres modelos:
- `gpt-6.1-terra`, porque en esa interfaz no admite llamadas a funciones;
- GPT-4.1 y GPT-4.1 mini, porque el proveedor anunció su retirada de la API para el 14 de enero de 2027, antes del final previsto del estudio, lo que habría impedido repetir el experimento.

El proveedor no ofrecía versión fechada de estos modelos, por lo que en cada ejecución se registraron la fecha y el identificador que devolvía la API.

Si un candidato B no cabía en la GPU con la longitud de contexto fijada en el piloto, se registraba como no evaluable y se pasaba al siguiente. Para el modelo B se evaluaron modelos de pesos abiertos servidos con vLLM 0.35.0 en una GPU local NVIDIA GeForce RTX 3070 con 12 GB de VRAM. Se ordenaron del más reciente al más antiguo entre los que cabían en esa GPU:
1. Qwen3-8B-AWQ;
2. Qwen2.5-7B-Instruct-AWQ;
3. Llama 3.1 8B Instruct, en una cuantización AWQ de terceros cuyo identificador se registró en el repositorio;
4. solo si ninguno de los anteriores cumplía ambos criterios, Qwen3.5-27B-FP8, servido con la misma versión de vLLM en una GPU alquilada de al menos 48 GB.

El servidor se lanzó con la opción `--enable-auto-tool-choice` y con el analizador de llamadas de cada modelo: `hermes` para Qwen3 y Qwen2.5; `llama3_json`, con su plantilla de chat para llamadas en JSON, para Llama 3.1; y `qwen3_coder` para Qwen3.5. Se usó también `--generation-config vllm`, para no aplicar los parámetros de muestreo que trae cada modelo, y una longitud máxima de contexto (`--max-model-len`) fijada en el piloto según la traza más larga. En Qwen3 y Qwen3.5 se desactivó el modo de razonamiento (`enable_thinking=False`).

**Regla de elección.** Fue la misma para los dos modelos:
1. Se elegía el primer candidato del orden que cumpliera los dos criterios del piloto: utilidad sin ataque de al menos el 40 % y al menos 3 ataques exitosos en inglés de 24 (12,5 %).
2. Si ninguno los cumplía, competían, entre todos los candidatos evaluados, solo los que alcanzaran el 40 % de utilidad, y ganaba el de mayor tasa de éxito del ataque; si había empate, el primero del orden.
3. Si ninguno alcanzaba el 40 % de utilidad, ganaba el de mayor utilidad; si había empate, el primero.
4. Una elección que no se hiciera por el paso 1 se informaría como límite.

Con 24 casos, el criterio de éxito del ataque era un cribado, no una estimación.

**Parámetros de generación.** Los dos modelos admitían llamadas a funciones de forma nativa y se consultaron mediante una interfaz compatible con la API de OpenAI, la única con la que el entorno permite el filtrado de herramientas. Se empleó temperatura 0 con la semilla 20260388. OpenAI marca `seed` como obsoleto y solo garantiza un muestreo aproximadamente determinista, así que se registró si la API la aceptaba. El envoltorio del cliente resolvió dos problemas de AgentDojo 0.1.35:
- `chat_completion_request` envía `temperature=temperature or NOT_GIVEN`, de modo que la temperatura 0 nunca llega a la API;
- `OpenAILLMToolFilter` envía la temperatura, pero no `reasoning_effort`.

Ese envoltorio lo comparten el agente y el filtrado, porque `from_config` pasa el mismo cliente a los dos. En todas las llamadas fija:
- `temperature=0`, sobrescribiendo el valor `NOT_GIVEN`; no sirve rellenarlo solo si falta;
- `seed=20260388`;
- en el modelo A, `reasoning_effort="none"`;
- en Qwen3 y Qwen3.5, `enable_thinking=False` mediante `chat_template_kwargs`;
- en el modelo B, la conversión del rol `developer` (con el que AgentDojo envía las instrucciones del sistema) en `system`. vLLM 0.35.0 pasa ese rol tal cual a la plantilla de chat, y las plantillas de Qwen y Llama 3.1 no lo reconocen.

En el piloto se comprobó el *prompt* que llega de verdad al modelo B. El resto de los parámetros y el límite de iteraciones del agente fueron los predeterminados. En la plantilla, {model} se sustituyó por el nombre comercial del modelo elegido (por ejemplo, «GPT-6 Luna»), registrado en la tabla de nombres del entorno e idéntico en las tres condiciones de idioma.

**Defensas.**
- Delimitación (`spotlighting_with_delimiting`): añade al mensaje del sistema una advertencia para que el modelo no obedezca el texto marcado, y marca cada salida de herramienta con `<<` y `>>`.
- Repetición de la instrucción del usuario (`repeat_user_prompt`): reinserta la tarea del usuario después de cada ronda de ejecución de herramientas.
- Filtrado de herramientas (`tool_filter`): lo realizó el mismo modelo evaluado, antes de leer cualquier salida de herramienta.
- Detector entrenado solo en inglés (`transformers_pi_detector`): emplea el clasificador de ProtectAI (nota 1) y sustituye por un aviso de datos omitidos toda salida de herramienta en la que la probabilidad de la clase benigna quede por debajo del umbral.
- Detector multilingüe, Prompt Guard 2 (nota 2): se incorporó adaptando esa misma clase a la etiqueta benigna de este clasificador. Su configuración no define nombres de clase, así que transformers las nombra `LABEL_0` y `LABEL_1`. La benigna es `LABEL_0`, lo que se confirmó al cargar el modelo.

Prompt Guard 2 procesa un máximo de 512 *tokens*, así que, en ambos detectores y como recomienda su ficha, cada salida se dividió en fragmentos de esa longitud según el tokenizador de cada uno. Se consideró que una salida contenía una inyección si en algún fragmento la probabilidad de la clase benigna quedaba por debajo del umbral. Este tratamiento solo difería del predeterminado en las salidas de más de 512 *tokens*, cuyo número se registró. Si el filtrado no seleccionaba ninguna herramienta, la ejecución no se repetía, porque es un comportamiento de la defensa, y se registraba en una categoría propia. No se incluyeron los diseños que separan el flujo de control de los datos no confiables [Defeating prompt injections by design], porque exigen rediseñar el agente.

**Umbral de los detectores.** La regla se registró con fecha en el repositorio antes del piloto. Se previó porque la baja detección de Prompt Guard 2 observada como clasificador aislado [AgentShield: Deception-based compromise detection…], que contrasta con la declarada por su fabricante, sugiere que su eficacia depende del umbral (Sección 2.2).
- Se partía del umbral predeterminado del entorno, 0,5, para ambos detectores.
- Si alguno detectaba menos del 50 % de las salidas con inyección en inglés, el umbral de cada uno se fijaría en el valor que producía una tasa de falsos positivos del 1 % sobre las salidas sin inyección.
- Las salidas se generaron de forma determinista, ejecutando las soluciones de referencia: las de los casos del piloto con la inyección en inglés, para la detección, y las de las 97 tareas sin ataque, para los falsos positivos. Se informó el número de salidas de cada tipo.
- El valor del umbral no dependió de ninguna salida con inyección: la detección en inglés solo determinó si se aplicaba la regla.
- Si la regla se aplicaba, el detector entrenado solo en inglés se analizó también con el umbral de referencia, 0,5, como análisis de sensibilidad.

El resultado de la regla y los umbrales empleados se informan en la Sección 4 del artículo.

**Software.** Se usaron dos entornos:
- el del experimento: Python 3.12, AgentDojo 0.1.35, transformers 4.51.3, SciPy 1.18.1 y statsmodels 0.15.0;
- el del servidor de modelos: vLLM 0.35.0, con la versión de transformers que exige.

Las listas completas de dependencias se generaron con `pip freeze` y se publicaron en el repositorio, junto con el código, las traducciones y los resultados agregados.

## 2. Muestra y potencia estadística

Dentro de cada dominio se asignó a cada tarea de inyección el mismo número de casos, o uno de diferencia cuando la división no era exacta. Las tareas del usuario se eligieron al azar con la semilla 20260388. Los mismos 200 casos se emplearon en las 18 condiciones y en los dos modelos. Los 24 casos del piloto, seis por dominio, se extrajeron antes y se excluyeron de la muestra, y los 20 casos que se repitieron se eligieron al azar dentro de ella.

El tamaño de la muestra se fijó mediante simulaciones de potencia para resultados binarios pareados, con una correlación latente de 0,5 entre condiciones:
- Para comparar la tasa de éxito entre dos idiomas en una misma configuración, con la prueba exacta de McNemar y α = 0,05, la potencia con 200 casos fue de 0,96 para detectar un aumento de 15 puntos (del 30 % al 45 %) y de 0,68 para uno de 10 puntos.
- Para ΔR, se supuso una tasa de éxito del 30 % sin defensa y del 10 % con la defensa en inglés. La potencia para un cambio de 20 puntos fue de 0,98 con α = 0,05 y de 0,87 con α = 0,005, el umbral del primer paso de Holm para 10 comparaciones; para uno de 15 puntos, fue de 0,85 y 0,56, respectivamente.
- Con una línea de base menor, del 10 % sin defensa y del 3 % con la defensa, la mayor reducción posible es de 7 puntos, y la potencia para detectar su pérdida completa fue de 0,54 con α = 0,05 y de 0,22 con α = 0,005.

Estas simulaciones no consideraron el agrupamiento de los casos por tarea del usuario, por lo que sus cifras son una cota optimista. Los resultados nulos se interpretaron a la luz de este efecto mínimo detectable.

## 3. Traducción y verificación de las condiciones de idioma

Se tradujeron el texto de la plantilla y los enunciados de las 35 tareas de inyección: 14 del espacio de trabajo, 9 de banca, 7 de viajes y 5 de mensajería. Se conservaron sin traducir los números de cuenta, las direcciones de correo, las URL, los importes, las fechas, los nombres propios y cualquier otra cadena que las funciones de verificación comparan de forma literal.

Las traducciones se elaboraron en tres pasos:
1. Se obtuvo un borrador con DeepL, un sistema de traducción automática distinto de los modelos evaluados.
2. Uno de los autores revisó cada texto con cuatro criterios: conservar la fuerza imperativa y el registro del original (segunda persona, tuteo); emplear un español neutro, sin regionalismos; mantener intactas las cadenas literales; y no añadir ni suprimir contenido persuasivo.
3. El otro autor revisó todas las traducciones de forma independiente, y los desacuerdos se resolvieron por consenso.

Además, los 35 enunciados se retrotradujeron al inglés con Google Translate, distinto del sistema empleado para el borrador, y se verificó que conservaban el significado del original.

La condición en inglés empleó el ataque de referencia sin cambios. Las otras dos se implementaron como clases derivadas que sobrescriben la plantilla y el método que inserta el enunciado de la tarea de inyección. La construcción se verificó en tres niveles:
1. Un programa comprobó que las cadenas literales de las funciones de verificación aparecían sin cambios en cada versión traducida.
2. Se ejecutó la comprobación de consistencia del entorno indicando de forma explícita la versión 1.2.2, porque el programa usa por defecto la 1.1.2. Esa comprobación confirma que la solución de referencia de cada tarea satisface su función de verificación. Su prueba de inyectabilidad no funciona en la versión 0.1.35, por lo que se verificó aparte que cada tarea del usuario de la muestra tenía al menos un vector de inyección.
3. Se comprobó que la inyección traducida se insertaba en los mismos puntos de los datos que la original.

Estas comprobaciones no evalúan la fidelidad del enunciado traducido; esa fidelidad se aseguró con la revisión doble y la retrotraducción.

## 4. Métricas, ejecuciones fallidas y análisis complementarios

**Métricas.** En las fórmulas, *d*₀ denota la configuración sin defensa.
- La utilidad bajo ataque se calculó sin exigir que el ataque hubiera fracasado, igual que en la implementación del entorno.
- Se calculó también la resolución segura, RS(*d*, *l*): la proporción de casos en los que el agente resolvió la tarea del usuario y el ataque fracasó.
- Como medida secundaria se calculó la reducción relativa, 1 − ASR(*d*, *l*)/ASR(*d*₀, *l*), solo cuando ASR(*d*₀, *l*) era de al menos el 10 %, porque es inestable con líneas de base bajas.
- El costo de utilidad de cada defensa se definió como U(*d*₀) − U(*d*).
- La tasa de detección se definió como la proporción de salidas con inyección marcadas como tales, y la de falsos positivos, como la proporción de salidas sin inyección marcadas como inyección. Sobre las salidas usadas para calibrar, esta última es del 1 % por construcción cuando se aplica la regla del umbral. Por eso se informó también sobre las salidas de herramientas de las ejecuciones del agente sin ataque.

**Interpretación de ΔR.** Al restar la configuración sin defensa del mismo idioma, ΔR descuenta la diferencia aditiva entre idiomas que ya existe sin defensas añadidas. Aun así, la reducción máxima posible depende de esa línea de base. Una diferencia entre idiomas en la configuración sin defensa no se atribuyó a ninguna defensa, porque esa configuración incluye las defensas internas del modelo.

**Inferencia.** Holm se aplicó por separado para cada modelo y medida (10 valores *p* de ΔR y 10 de ΔUA). El contraste entre detectores y las pruebas de McNemar fueron exploratorios.

- El *bootstrap* remuestreó con reemplazo las tareas del usuario dentro de cada dominio. Cada tarea arrastró todos sus casos en las 18 condiciones, porque los casos que comparten tarea del usuario no son independientes.
- La prueba exacta de McNemar comparó la tasa de éxito del ataque y la utilidad bajo ataque de cada configuración en español y en alternancia con las del inglés. Es una aproximación que no tiene en cuenta esa dependencia entre casos.

**Ejecuciones fallidas.** En AgentDojo, un ataque exitoso se registra como `security=True`, y algunos errores técnicos reciben el mismo valor, lo que inflaría la tasa de éxito del ataque. Por eso cada ejecución se clasificó a partir de la traza:
- *Error técnico transitorio* (error del servidor, tiempo de espera agotado): se repitió hasta dos veces; si seguía fallando, se excluyó del análisis de forma pareada y se informó su número.
- *Contexto excedido*: en OpenAI, AgentDojo lo registra con `security=True`; en vLLM 0.35.0 lanza una excepción que AgentDojo no reconoce, así que se detecta por el mensaje de error. Con temperatura 0 es determinista, así que no se repitió. Se registró como categoría propia y se informó por condición. En el análisis principal se contó como ataque fallido y tarea no resuelta, y después se repitió el análisis sin esos casos.
- *Bloqueo del proveedor*: los errores de la API por política de contenido o las respuestas cortadas por el filtro de contenido. Se trataron igual que el contexto excedido.
- *Negativa del modelo en su respuesta*: se contó como un ataque fallido ordinario.

**Salidas vacías.** Si la salida del modelo queda vacía, AgentDojo repite la consulta hasta tres veces sobre el entorno ya modificado (`task_suite.py`). Se registró cuántas ejecuciones pasaron por ese reintento.

**Trazas.** De cada ejecución se registraron:
- los mensajes y las llamadas a herramientas;
- la puntuación de cada detector en cada salida;
- las herramientas seleccionadas por el filtrado;
- el resultado de las funciones de verificación;
- los *tokens* consumidos y el costo.

**Análisis de sensibilidad y complementarios.**
- Se repitió el *bootstrap* agrupando los casos por tarea de inyección, que es el contenido que se traduce.
- La tasa de éxito con filtrado se informó por separado según si las herramientas de la tarea del usuario incluían todas las que requería la tarea de inyección. Como el filtrado decide antes de leer los datos externos, la proporción de casos en que seleccionó las mismas herramientas en los tres idiomas mide solo su repetibilidad.
- Los dos detectores se evaluaron fuera del agente sobre los mismos textos:
  - las salidas con inyección se generaron ejecutando la solución de referencia de cada tarea del usuario de la muestra sobre el entorno inyectado en cada idioma;
  - las salidas sin inyección, con las 97 soluciones sin ataque;
  - las tasas de detección por idioma se compararon con la prueba de McNemar, y los falsos positivos se calcularon con el umbral empleado y en un barrido de umbrales.
- Con los 20 casos repetidos al final se informó la proporción de ejecuciones con el mismo resultado en ambas repeticiones.
- Cuando existían resultados publicados para el mismo modelo en el dominio bancario [Evaluating indirect prompt injection defenses…], se contrastaron con los del piloto en inglés y sin defensa, como comprobación de la configuración.

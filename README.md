# thesis-raw-results

Resultados crudos de `benchmarks/run_eval.py` (repo de la tesis), organizados por máquina, experimento,
modelo, corrida y, para AWQ/RTN, por **backend (kernel) de gptqmodel**.

Este README explica cómo agregar resultados nuevos sin romper la estructura ni la notebook
`plots/plots_quantized.ipynb`, que lee todo lo que encuentra en `**/raw/*.json`.

## Estructura

```
<MÁQUINA>/                         Atom (AMD Radeon AI PRO R9700) | Gordito (NVIDIA A30)
  results/ , results_autobatch/    experimentos viejos de modelos base (sin backends)
  quantized/
    <modelo>/                      llama (Llama-3.1-8B) | qwen (Qwen3-8B-Base)
      results_quantized/           corrida 0
      results_quantized-run1/      corrida 1
      results_quantized-run2/      corrida 2
        raw/                       SOLO base fp16 y NF4 (bitsandbytes): no usan kernel AWQ
        resultados_quantized*.xlsx Excel de la corrida original (incluye los 4 métodos)
        *.log                      logs de la corrida original
        <backend>/                 una carpeta por backend AWQ evaluado en esa corrida
          raw/                     AWQ y RTN de ese backend (2 JSON)
          resultados_*.xlsx        Excel que generó run_eval.py para ese backend (si existe)
          run_*.log                log de esa corrida (si existe)
  finetuned/                       QLoRA (benchmarks/run_finetuned.sh), bf16, sin repetir corridas
    <modelo>/                      llama, qwen
      results_finetuned/
        raw/                       baseline: el mismo modelo en NF4 sin adapter (nombre original)
        resultados_*.xlsx, logs/   del baseline (logs/ también tiene train_qlora_*.log si existe)
        <tarea>-s<seed>/           un adapter (boolq-s0, wic-s0, openbookqa-s0)
          raw/<Modelo>-qlora.json  evaluación con el adapter (renombrado, contenido sin tocar)
          resultados_*.xlsx, logs/ Excel y logs de su evaluación
          train/                   train_meta.json (config, loss/eval history, tiempos), loss.png,
                                   train.log si existe
```

### finetuned/

- Origen: `benchmarks/results_finetuned-<Modelo>-{baseline,<tarea>-s<seed>}/` (raw/, Excel, logs/) y
  `finetune/adapters/<Modelo>-<tarea>-s<seed>/{train_meta.json,loss.png}` (`loss.png` con `finetune/plot_loss.py`).
- Tareas evaluadas: boolq, wic, openbookqa, sqac, mmlu (sqac y mmlu no se entrenan: miden olvido).
- QLoRA: base NF4 + double quant, LoRA r=64 alpha=16, `adamw_torch`, 3 épocas, seed 0.
- Se evalúa en bf16, no fp16 como `quantized/`: comparar los adapters contra el baseline de esta carpeta.
- `[ERROR]` en el log de entrenamiento = segfault de HAMI al cerrar, después de guardar; el adapter está bien.

`finetuned/` todavía no lo lee `plots/thesis_data.py`. Cambios necesarios:

1. `EXPERIMENT` fijo en `"quantized"`: también recorrer `finetuned` y agregar columna `experiment`.
2. `SUFFIX_METHODS`: agregar `"qlora": "QLoRA"` (archivo `<Modelo>-qlora.json`). El baseline mantiene
   el nombre original y cae en NF4.
3. En `finetuned`, la subcarpeta `<tarea>-s<seed>` no es un backend: guardarla en columna `adapter`
   (`none` para el baseline) y no chequearla contra `linear_impl`.
4. Clave de duplicados: agregar `adapter` (si no, los 3 adapters chocan).
5. `TASKS`: agregar mmlu.

Estado actual:

| máquina | backends en cada corrida | env conda |
|---|---|---|
| Atom | `torch_awq/` (lo que eligió `auto`), `gemm_triton/`, `exllama_v2/` | `rocm72`, `rocm72`, `awqkern` |
| Gordito | `marlin/` (lo que eligió `auto`), `exllama_v2/`, `gemm/` | `benchmarks` (marlin: —) |

## Reglas

1. **La carpeta de backend se nombra por el kernel que se usó de verdad, no por lo que se pidió.**
   Nunca usar `auto/`: hay que mirar `perf.linear_impl` del JSON y traducirlo con esta tabla:

   | `linear_impl` (última parte) | carpeta |
   |---|---|
   | `AwqTorchLinear` | `torch_awq` |
   | `AwqMarlinLinear` | `marlin` |
   | `AwqGEMMTritonLinear` | `gemm_triton` |
   | `AwqExllamaV2Linear` | `exllama_v2` |
   | `AwqGEMMLinear` | `gemm` |
   | `AwqMacheteLinear` | `machete` |
   | `AwqGEMVLinear` / `AwqGEMVFastLinear` | `gemv` / `gemv_fast` |

   `Linear` (base fp16) y `Linear4bit` (NF4) van en el `raw/` de la corrida, nunca en una carpeta de backend.
   Si un JSON trae `perf.awq_backend`, tiene que coincidir con la carpeta (run_eval.py ya aborta si no).

2. **Nombre de los JSON: el mismo que los originales, sin sufijo de backend.**
   `run_eval.py` nombra el raw con el model_args, así que con `awq_backend=X` sale
   `..._quantized_<Modelo>-awq_awq_backend_X.json`. Al copiarlo hay que **quitar `_awq_backend_X`**:
   `..._quantized_<Modelo>-awq.json`. La notebook saca modelo y método del final del nombre
   (`-awq`, `-rtn`); con el sufijo lo toma como baseline. El backend igual queda guardado
   dentro del JSON (`linear_impl`, `awq_backend`, `conda_env`).

3. **El contenido de los JSON no se edita.** Solo se mueven/copian/renombran archivos.

4. **Cada corrida N de un backend va dentro de la carpeta de la corrida N** (`results_quantized`,
   `-run1`, `-run2`), aunque se haya corrido otro día. Mismos BENCHMARKS, BATCH_SIZE, NUM_FEWSHOT y
   DTYPE que la corrida original (hoy: `boolq wic openbookqa sqac`, 8, 0, float16): verificarlo en `cfg`.

5. Los Excel y logs de cada backend van dentro de su carpeta de backend; los de la corrida original
   quedan en la raíz de la corrida.

## Cómo agregar resultados nuevos (paso a paso)

Ejemplo: en Gordito se corrió `run_eval.py --exp quantized_exllamav2-run1` con
`MODELS="<qdir>/<Modelo>-awq,awq_backend=exllama_v2 <qdir>/<Modelo>-rtn,awq_backend=exllama_v2"`,
lo que deja `benchmarks/results_quantizedexllamav2-run1/{raw/*.json, resultados_*.xlsx}`
(`--exp` saca los `_` del nombre de la carpeta).

1. Trabajar en una rama, nunca directo en `main`:
   ```bash
   cd raw_results && git checkout multiple_backends   # o una rama nueva desde ahí
   ```
2. Mirar qué kernel se usó realmente y que las tareas estén completas:
   ```bash
   python3 -c "import json,sys; d=json.load(open(sys.argv[1])); print(d['perf']['linear_impl'], d['perf'].get('awq_backend'), d['perf'].get('conda_env'), d['tasks_done'], d['cfg'])" <archivo.json>
   ```
3. Copiar a la carpeta que corresponde (máquina / modelo / corrida / backend según la tabla de la regla 1),
   quitando el sufijo `_awq_backend_<x>`:
   ```bash
   SRC=../benchmarks/results_quantizedexllamav2-run1
   DST=Gordito/quantized/llama/results_quantized-run1/exllama_v2
   mkdir -p $DST/raw
   for j in $SRC/raw/*.json; do n=$(basename $j); cp -p $j $DST/raw/${n%_awq_backend_exllama_v2.json}.json; done
   cp -p $SRC/resultados_*.xlsx $DST/
   cp -p <log de la corrida> $DST/        # si hay
   ```
   Si el raw se generó **sin** `awq_backend` (backend `auto`), el nombre ya está bien: solo se decide la
   carpeta mirando `linear_impl`, y se mueve con `git mv` si ya estaba versionado.
4. Validar toda la estructura (no tiene que listar inconsistencias):
   ```bash
   python3 - <<'EOF'
   import json, glob, collections
   EXP = {"torch_awq": "AwqTorchLinear", "marlin": "AwqMarlinLinear", "gemm_triton": "AwqGEMMTritonLinear",
          "exllama_v2": "AwqExllamaV2Linear", "gemm": "AwqGEMMLinear", "machete": "AwqMacheteLinear"}
   cnt, bad = collections.Counter(), []
   for f in glob.glob("*/quantized/*/results_quantized*/**/raw/*.json", recursive=True):
       p = f.split("/"); folder = p[4]
       d = json.load(open(f)); impl = d["perf"]["linear_impl"].split(".")[-1]
       if folder == "raw":
           ok = impl in ("Linear", "Linear4bit")
       else:
           ok = (impl == EXP.get(folder) and d["perf"].get("awq_backend") in (None, folder)
                 and "_awq_backend_" not in f
                 and {"boolq", "wic", "openbookqa", "sqac"} <= set(d["tasks_done"]))
       cnt[(p[0], p[2], folder)] += 1
       if not ok: bad.append((f, impl))
   for k, v in sorted(cnt.items()): print(k, v)
   print("inconsistencias:", bad)
   EOF
   ```
   Cada carpeta de backend debería tener 2 JSON (awq y rtn) por corrida.
5. Commit en la rama (sin push salvo que se pida), describiendo máquina, backend y corridas agregadas.

## Cómo se generan los backends forzados

`run_eval.py` (rama `multiple_backends` del repo de la tesis) acepta `awq_backend=<nombre>` en la entrada
de `MODELS`, que se traduce en `quantization_config=AwqConfig(bits=4, backend=<nombre>)`. Después de cargar
verifica que todas las capas sean de la clase esperada y, si no, aborta sin escribir el raw. Todos los
JSON nuevos guardan `conda_env`; los forzados además `awq_backend`.

Script de referencia (Atom): `benchmarks/backend_results/run_backends.sh [SUFIJO ...]`, p. ej.
`run_backends.sh -run1 -run2`. En Atom `exllama_v2` solo funciona en el env `awqkern`
(`source ~/awq_kernel_lab/env.sh`, ver `~/awq_kernel_lab/INFORME.md`). En Gordito (CUDA) los backends
disponibles son otros: confirmar con `linear_impl` qué se cargó antes de elegir la carpeta.

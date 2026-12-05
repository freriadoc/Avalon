@echo off
rem Avalon on Windows: Qwen3.8-Flash-Next or Qwen4-35B-A3B with MTP, 256k context, OpenAI-compatible API on
rem http://%HOST%:%PORT% (default http://127.0.0.1:8080).
rem Settings (environment): AVALON_MODEL (qwen3.8 or qwen4, default qwen3.8), MODEL_DIR, ROCM_PATH / HIP_PATH,
rem SERVER, AVALON_DRAFT_VOCAB (en-fr, cjk, latin, fr, cyrillic, arabic, en or full; default en-fr),
rem AVALON_LANGFIX (Qwen4: 1 or a LoRA strength e.g. 0.5; off by default), HOST, PORT;
rem LLAMA_API_KEY is read by llama-server. Extra arguments go to llama-server (e.g. -c 65536).
setlocal

for %%I in ("%~dp0..") do set "AVALON_DIR=%%~fI"
if not defined AVALON_MODEL set "AVALON_MODEL=qwen3.8"
if not defined HOST set "HOST=127.0.0.1"
if not defined PORT set "PORT=8080"
if not defined SERVER set "SERVER=%AVALON_DIR%\build\bin\llama-server.exe"

set "ROCM_BIN="
if defined ROCM_PATH if exist "%ROCM_PATH%\bin" set "ROCM_BIN=%ROCM_PATH%\bin"
if not defined ROCM_BIN if defined HIP_PATH if exist "%HIP_PATH%\bin" set "ROCM_BIN=%HIP_PATH%\bin"
if not defined ROCM_BIN (
    echo error: ROCM_PATH or HIP_PATH is not set, install ROCm 10.2 or AMD HIP SDK
    goto :fail
)
if not exist "%SERVER%" (
    echo error: %SERVER% not found, build llama-server first ^(docs\build.md^)
    goto :fail
)

if /i "%AVALON_MODEL%"=="qwen4" goto :model_qwen4
if /i "%AVALON_MODEL%"=="qwen3.8" goto :model_qwen38
if /i "%AVALON_MODEL%"=="qwen38" goto :model_qwen38
echo error: AVALON_MODEL=%AVALON_MODEL%: qwen3.8 or qwen4
goto :fail

:model_qwen4
if not defined MODEL_DIR set "MODEL_DIR=%USERPROFILE%\Avalon-models\Qwen4-35B-A3B-Avalon-GGUF"
set "MAIN_GGUF=Qwen4-35B-A3B-Avalon-IQ4K-00001-of-00003.gguf"
set "MTP_GGUF=MTP\mtp-Qwen4-35B-A3B-shared-Q8_0.gguf"
if not exist "%MODEL_DIR%\%MTP_GGUF%" if exist "%MODEL_DIR%\mtp-Qwen4-35B-A3B-Q8_0.gguf" set "MTP_GGUF=mtp-Qwen4-35B-A3B-Q8_0.gguf"
set "SPEC=--spec-type draft-mtp --spec-draft-n-max 2 -ubd 1024"
if not defined GGML_CUDA_MOE_CACHE_MIN_EXPERT_KB set "GGML_CUDA_MOE_CACHE_MIN_EXPERT_KB=256"
set "VISION="
if exist "%MODEL_DIR%\mmproj-Qwen4-35B-A3B-Q8_0.gguf" set "VISION=--mmproj mmproj-Qwen4-35B-A3B-Q8_0.gguf --no-mmproj-offload"
set "LORA_FILE=qwen4-35b-a3b-multilingual-fix.gguf"
goto :model_done

:model_qwen38
if not defined MODEL_DIR set "MODEL_DIR=%USERPROFILE%\Avalon-models\Qwen3.8-Flash-Next-Avalon-GGUF"
set "MAIN_GGUF=Qwen3.8-Flash-Next-Avalon-IQ3KS-00001-of-00033.gguf"
set "MTP_GGUF=MTP\mtp-Qwen3.8-Flash-Next-shared-IQ3K-IQ4NL-nohead.gguf"
if not exist "%MODEL_DIR%\%MTP_GGUF%" if exist "%MODEL_DIR%\MTP\mtp-Qwen3.8-Flash-Next-shared-IQ3K-IQ4NL-FR65k.gguf" (
    set "MTP_GGUF=MTP\mtp-Qwen3.8-Flash-Next-shared-IQ3K-IQ4NL-FR65k.gguf"
    if not defined AVALON_DRAFT_VOCAB set "AVALON_DRAFT_VOCAB=full"
)
set "SPEC=--spec-type ngram-simple,draft-mtp -ubd 256"
set "VISION="
if exist "%MODEL_DIR%\mmproj-F16.gguf" set "VISION=--mmproj mmproj-F16.gguf --no-mmproj-offload"
set "LORA_FILE="

:model_done
if not exist "%MODEL_DIR%\%MAIN_GGUF%" (
    echo error: %MAIN_GGUF% not found in %MODEL_DIR% ^(set MODEL_DIR or AVALON_MODEL^)
    goto :fail
)

if not defined AVALON_DRAFT_VOCAB set "AVALON_DRAFT_VOCAB=en-fr"
set "DRAFT_VOCAB="
if /i "%AVALON_DRAFT_VOCAB%"=="full" goto :vocab_done
set "VOCAB_FILE=%AVALON_DIR%\data\draft-vocab\%AVALON_DRAFT_VOCAB%.bin"
if not exist "%VOCAB_FILE%" (
    echo error: AVALON_DRAFT_VOCAB=%AVALON_DRAFT_VOCAB%: %VOCAB_FILE% not found
    goto :fail
)
set DRAFT_VOCAB=--spec-draft-vocab "%VOCAB_FILE%"
:vocab_done

set "LANGFIX="
if not defined LORA_FILE goto :langfix_done
if not defined AVALON_LANGFIX goto :langfix_done
if "%AVALON_LANGFIX%"=="0" goto :langfix_done
if not exist "%MODEL_DIR%\%LORA_FILE%" (
    echo error: AVALON_LANGFIX=%AVALON_LANGFIX%: %MODEL_DIR%\%LORA_FILE% not found
    goto :fail
)
if "%AVALON_LANGFIX%"=="1" (
    set "LANGFIX=--lora %LORA_FILE%"
) else (
    set "LANGFIX=--lora-scaled %LORA_FILE%:%AVALON_LANGFIX%"
)
:langfix_done

rem the HIP / rocBLAS runtime DLLs
set "PATH=%ROCM_BIN%;%PATH%"

cd /d "%MODEL_DIR%"
"%SERVER%" -m "%MAIN_GGUF%" ^
  -c 262144 -b 32768 -ub 32768 -fa on -ctk q8_0 -ctv q4_0 --jinja --parallel 1 ^
  -md "%MTP_GGUF%" %SPEC% %DRAFT_VOCAB% ^
  -ctkd q8_0 -ctvd q8_0 %VISION% %LANGFIX% ^
  --host %HOST% --port %PORT% %*
if errorlevel 1 goto :fail
exit /b 0

:fail
pause
exit /b 1

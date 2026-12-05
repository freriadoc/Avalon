@echo off
rem Avalon on Windows: Qwen3.8-Flash-Next or Qwen4-35B-A3B with MTP, 256k context, OpenAI-compatible API on
rem http://%HOST%:%PORT% (default http://127.0.0.1:8080).
rem Settings (environment): AVALON_MODEL (qwen3.8 or qwen4, default qwen3.8), MODEL_DIR, ROCM_PATH / HIP_PATH,
rem HOST, PORT; LLAMA_API_KEY is read by llama-server. Extra arguments go to llama-server (e.g. -c 65536).
setlocal

if not defined AVALON_MODEL set "AVALON_MODEL=qwen3.8"
if not defined HOST set "HOST=127.0.0.1"
if not defined PORT set "PORT=8080"
set "SERVER=%~dp0..\build\bin\llama-server.exe"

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

if /i "%AVALON_MODEL%"=="qwen4" (
    if not defined MODEL_DIR set "MODEL_DIR=%USERPROFILE%\Avalon-models\Qwen4-35B-A3B-Avalon-GGUF"
    set "MAIN_GGUF=Qwen4-35B-A3B-Avalon-IQ4K-00001-of-00003.gguf"
    set "MTP_GGUF=mtp-Qwen4-35B-A3B-Q8_0.gguf"
    set "SPEC=--spec-type draft-mtp --spec-draft-n-max 2 -ubd 1024"
    if not defined GGML_CUDA_MOE_CACHE_MIN_EXPERT_KB set "GGML_CUDA_MOE_CACHE_MIN_EXPERT_KB=256"
    set "VISION="
) else (
    if not defined MODEL_DIR set "MODEL_DIR=%USERPROFILE%\Avalon-models\Qwen3.8-Flash-Next-Avalon-GGUF"
    set "MAIN_GGUF=Qwen3.8-Flash-Next-Avalon-IQ3KS-00001-of-00033.gguf"
    set "MTP_GGUF=MTP\mtp-Qwen3.8-Flash-Next-shared-IQ3K-IQ4NL-FR65k.gguf"
    set "SPEC=--spec-type ngram-simple,draft-mtp -ubd 256"
    set "VISION="
    if exist "%MODEL_DIR%\mmproj-F16.gguf" set "VISION=--mmproj mmproj-F16.gguf --no-mmproj-offload"
)

if not exist "%MODEL_DIR%\%MAIN_GGUF%" (
    echo error: %MAIN_GGUF% not found in %MODEL_DIR% ^(set MODEL_DIR or AVALON_MODEL^)
    goto :fail
)

rem the HIP / rocBLAS runtime DLLs
set "PATH=%ROCM_BIN%;%PATH%"

cd /d "%MODEL_DIR%"
"%SERVER%" -m "%MAIN_GGUF%" ^
  -c 262144 -b 32768 -ub 32768 -fa on -ctk q8_0 -ctv q4_0 --jinja --parallel 1 ^
  -md "%MTP_GGUF%" %SPEC% ^
  -ctkd q8_0 -ctvd q8_0 %VISION% ^
  --host %HOST% --port %PORT% %*
if errorlevel 1 goto :fail
exit /b 0

:fail
pause
exit /b 1

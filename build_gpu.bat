@echo off
rem MSVC 14.52 (VS 18) is newer than CUDA 13.3 supports: plain nvcc crashes in cudafe++; these two flags work.
call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" >nul 2>nul
cd /d %~dp0
set F=-O3 -arch=sm_86 -allow-unsupported-compiler -D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH
nvcc %F% -DD=2 bench_gpu.cu -o benchgpu2 || exit /b 1
nvcc %F% -DD=3 bench_gpu.cu -o benchgpu3 || exit /b 1
echo built

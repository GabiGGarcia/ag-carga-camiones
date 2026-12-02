@echo off
REM ============================================================
REM  Proyecto P4 IA - Carga de paquetes en 2 camiones con AG
REM  Menu para instalar, ejecutar y subir el proyecto a GitHub.
REM  Debe estar en la misma carpeta que ag_camiones.py
REM ============================================================
chcp 65001 >nul
title Proyecto AG - Carga de 2 camiones

REM Ir a la carpeta donde esta este archivo .bat
cd /d "%~dp0"

REM Buscar Python: primero el lanzador "py", luego "python"
set "PY="
where py >nul 2>&1 && set "PY=py"
if not defined PY (
    where python >nul 2>&1 && set "PY=python"
)
if not defined PY (
    echo.
    echo [ERROR] No se encontro Python.
    echo Instala Python 3.10 o superior desde https://www.python.org/downloads/
    echo y marca la opcion "Add python.exe to PATH" al instalar.
    pause
    exit /b 1
)

:menu
cls
echo ============================================================
echo   OPTIMIZACION DE CARGA EN 2 CAMIONES - ALGORITMO GENETICO
echo ============================================================
echo   1. Instalar librerias (solo la primera vez)
echo   2. Ejecutar el algoritmo en consola (CSV y graficas)
echo   3. Ejecutar la comparacion con otros algoritmos
echo   4. Abrir la interfaz web (Streamlit)
echo   5. Subir el proyecto a GitHub
echo   6. Salir
echo ============================================================
set "OP="
set /p "OP=Elige una opcion (1-6): "

if "%OP%"=="1" goto instalar
if "%OP%"=="2" goto consola
if "%OP%"=="3" goto comparacion
if "%OP%"=="4" goto web
if "%OP%"=="5" goto github
if "%OP%"=="6" exit /b 0
echo Opcion no valida.
pause
goto menu

:instalar
echo.
echo Instalando pandas, matplotlib y streamlit...
%PY% -m pip install -r requirements.txt
echo.
pause
goto menu

:consola
echo.
%PY% ag_camiones.py
echo.
echo Archivos generados en esta carpeta: CSV y graficas PNG.
pause
goto menu

:comparacion
echo.
%PY% experimentos_informe.py
echo.
pause
goto menu

:web
echo.
echo Abriendo la interfaz en el navegador (http://localhost:8501)...
echo Para cerrarla, vuelve a esta ventana y presiona Ctrl + C.
%PY% -m streamlit run app_camiones.py
pause
goto menu

:github
echo.
where git >nul 2>&1
if errorlevel 1 (
    echo [ERROR] No se encontro Git.
    echo Instalalo desde https://git-scm.com/download/win y vuelve a intentar.
    pause
    goto menu
)
REM Crear el repositorio local solo si no existe
if not exist ".git" (
    git init
    git branch -M main
)
git add .
set "MSG="
set /p "MSG=Mensaje del commit (Enter = Actualizacion del proyecto): "
if not defined MSG set "MSG=Actualizacion del proyecto"
git commit -m "%MSG%"
REM Pedir la URL del repositorio solo la primera vez
git remote get-url origin >nul 2>&1
if errorlevel 1 goto pedirurl
goto subir

:pedirurl
echo.
echo Crea primero un repositorio VACIO en github.com (sin README).
set "URL="
set /p "URL=Pega la URL del repositorio (https://github.com/usuario/repo.git): "
if not defined URL (
    echo No se ingreso ninguna URL.
    pause
    goto menu
)
git remote add origin "%URL%"

:subir
git branch -M main
git push -u origin main
echo.
echo Si pidio usuario y contrasena: la contrasena es un token de GitHub
echo (Settings - Developer settings - Personal access tokens).
pause
goto menu

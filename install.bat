@echo off
REM =====================================================================
REM  OptiX - installation sous Windows
REM =====================================================================
echo.
echo   Installation d'OptiX
echo   ---------------------------------------------------------------
echo.

python --version >nul 2>&1
if errorlevel 1 (
  echo [ERREUR] Python introuvable. Installe Python 3.9+ depuis python.org
  echo          en cochant "Add Python to PATH".
  pause
  exit /b 1
)

echo [1/3] Installation des dependances Python...
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
if errorlevel 1 (
  echo [ERREUR] Echec de l'installation des dependances.
  pause
  exit /b 1
)

echo.
echo [2/3] Compilation du moteur C++...
python setup.py build_ext --inplace
if errorlevel 1 (
  echo.
  echo [AVERTISSEMENT] La compilation a echoue.
  echo   OptiX fonctionnera quand meme, avec le moteur Python de repli
  echo   ^(mêmes resultats, calculs plus lents^).
  echo.
  echo   Pour activer le moteur C++, installe "Microsoft C++ Build Tools" :
  echo   https://visualstudio.microsoft.com/visual-cpp-build-tools/
  echo   puis relance ce script.
  echo.
) else (
  echo   Moteur C++ compile.
)

echo.
echo [3/3] Verification...
python -c "from optix.engine import backend_info; print('   Moteur actif :', backend_info()['detail'])"

echo.
echo   Installation terminee. Lance le dashboard avec :  python run.py
echo.
pause

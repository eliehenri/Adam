@echo off
cd /d %~dp0
set JAVA_HOME=C:\Users\Elie-Henri\AppData\Local\Packages\Microsoft.4297127D64EC6_8wekyb3d8bbwe\LocalCache\Local\runtime\java-runtime-delta\windows-x64\java-runtime-delta
set PATH=%JAVA_HOME%\bin;%PATH%
echo Using Java: %JAVA_HOME%
java -version
echo.
echo Building Adam Controller mod...
call gradlew.bat build --no-daemon
echo.
echo Exit code: %ERRORLEVEL%

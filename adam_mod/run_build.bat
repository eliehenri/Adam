@echo off
cd /d "%~dp0"
set "JAVA_HOME=C:\Users\Elie-Henri\AppData\Local\Packages\Microsoft.4297127D64EC6_8wekyb3d8bbwe\LocalCache\Local\runtime\java-runtime-delta\windows-x64\java-runtime-delta"
set "PATH=%JAVA_HOME%\bin;%PATH%"
java -classpath "gradle\wrapper\gradle-wrapper.jar" org.gradle.wrapper.GradleWrapperMain build --no-daemon > "%~dp0..\build_output.txt" 2>&1
echo Build exit code: %ERRORLEVEL% >> "%~dp0..\build_output.txt"

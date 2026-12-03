@echo off
title HalluGuard-RAG Demo Launcher
echo ===============================================================================
echo   HalluGuard-RAG: Launching CAT-3 Defense Demo & Model Engine
echo ===============================================================================
echo.
echo Opening Interactive Web Dashboard in your default browser...
start "" "%~dp0halluguard_rag_demo.html"
echo.
echo Running terminal pipeline verification...
echo.
node "%~dp0main.js"
pause


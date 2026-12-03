@echo off
REM Entrena las 3 semillas de RAM con su propia configuracion, una detras de otra.
REM Usa el procesador (para esta red pequena es mas rapido que la tarjeta grafica).
call .venv\Scripts\activate
set CUDA_VISIBLE_DEVICES=-1
python agent_cnn.py propia_ram_s1 --train
python agent_cnn.py propia_ram_s2 --train
python agent_cnn.py propia_ram_s3 --train
echo.
echo Terminado. Ya puedes cerrar esta ventana.
pause

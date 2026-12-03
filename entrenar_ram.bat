@echo off
REM Entrena las 3 semillas de RAM, una detras de otra (sirve sin tarjeta grafica)
call .venv\Scripts\activate
python agent_cnn.py igual_ram_s1 --train
python agent_cnn.py igual_ram_s2 --train
python agent_cnn.py igual_ram_s3 --train
echo.
echo Terminado. Ya puedes cerrar esta ventana.
pause

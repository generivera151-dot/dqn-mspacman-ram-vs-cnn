@echo off
REM Entrena las 3 semillas de la CNN, una detras de otra (computadora con tarjeta NVIDIA)
call .venv\Scripts\activate
python agent_cnn.py igual_cnn_s1 --train
python agent_cnn.py igual_cnn_s2 --train
python agent_cnn.py igual_cnn_s3 --train
echo.
echo Terminado. Ya puedes cerrar esta ventana.
pause

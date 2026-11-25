import RPi.GPIO as GPIO
import time
import struct

input_pin  = 13 #27
output_pin = 11 #17

version = "27_05_2024"
counter = 0

#GPIO.BOARD - numeration of pins as on the board
GPIO.setmode(GPIO.BOARD)
GPIO.setup(input_pin, GPIO.IN, pull_up_down= GPIO.PUD_DOWN)
GPIO.setup(output_pin, GPIO.OUT, initial= GPIO.LOW)

def log_timestamp():
	timestamp = int(time.time()*1000)
	timestamp_bytes = struct.pack("Q",timestamp)
	with open(f'timestamps_{version}.bin', mode='ab') as file:
		file.write(timestamp_bytes)

def comparator_triggered(channel):
	global counter 	
	GPIO.output(output_pin, GPIO.LOW)
	log_timestamp()
	counter +=1	
	print(counter)
	time.sleep(0.1)
	GPIO.output(output_pin, GPIO.HIGH)
	
GPIO.add_event_detect(input_pin, GPIO.RISING, callback=comparator_triggered)

try:
	message = input('Press Enter to quit\n\n')
finally:
	GPIO.cleanup()

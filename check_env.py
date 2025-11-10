# check_env.py
from dotenv import load_dotenv
import os

load_dotenv() # Load variables from .env

# Print the variables to see what Python is actually reading
print(f"Google Key: {os.getenv('GOOGLE_API_KEY')}")
print(f"Twilio SID: {os.getenv('TWILIO_ACCOUNT_SID')}")
print(f"Twilio Token: {os.getenv('TWILIO_AUTH_TOKEN')}")
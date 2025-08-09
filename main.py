from config import HF_API_KEY
import requests
from PIL import Image
import io
import os
from colorama import init, Fore, Style
import json

init(autoreset=True)

def query_hf_api(api_url, payload=None, files=None, method='POST'):
    headers ={
        "Authorization": f"Bearer {HF_API_KEY}"
    }
    try:
        if method.lower() == "post":
            response = requests.post(api_url, headers=headers, data=payload, files=files)
        else:
            response = requests.get(api_url, headers=headers, params=payload)
        return response.content
    except Exception as e:
        print(f"{Fore.RED}Error found while querying the API: {e}")
        raise

def get_basic_caption(image, model="nlpconnect/vit-gpt2-image-captioning", headers=None):
    print(f"{Fore.YELLOW}Generating caption for the image using vit-gpt2-image-captioning...")
    api_url = f"https://api-inference.huggingface.co/models/{model}"
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG")
    buffer.seek(0)
    if headers is None:
        headers = {"Authorization": f"Bearer {HF_API_KEY}"}
    response = requests.post(api_url, headers=headers, data=buffer.read())
    if response.status_code != 200:
        print(f"{Fore.RED}API Error: Status {response.status_code}")
        print(f"{Fore.RED}Response: {response.text}")
        return f"[Error] API returned status {response.status_code}"
    try:
        result = response.json()
    except Exception as e:
        print(f"{Fore.RED}Failed to decode API response: {e}")
        print(f"{Fore.RED}Raw response: {response.text}")
        return "[Error] Invalid API response"
    if isinstance(result, dict) and "error" in result:
        return f"[Error]{result['error']}"
    if isinstance(result, list) and len(result) > 0:
        caption = result[0].get("generated_text", "No Caption Generated")
    else:
        caption = "No Caption Generated"
    return caption

def generate_text(prompt, model="gpt2", max_new_tokens=60):
    print(f"{Fore.CYAN} Generating text with promt: {prompt}")
    api_url = f"https://api-inference.huggingface.co/models/{model}"
    payload = {
        "inputs": prompt,
        "parameters": {
            "max_new_tokens": max_new_tokens
        }
    }
    text_bytes = query_hf_api(api_url, payload=payload)
    try:
        result = json.loads(text_bytes.decode("utf-8"))
    except Exception as e:
        raise Exception("Failed to decode text generation response.")
    if isinstance(result, dict) and "error" in result:
        raise Exception(result["error"])
    generated = result[0].get("generated_text", "")
    return generated   

def truncate(text, word_limit):
    words = text.strip().split()
    return " ".join(words[:word_limit])

def print_menu():
    print(f"""{Style.BRIGHT}
{Fore.GREEN} Image to Text Conversion
Select Output Type:
1. Caption
2. Description
3. Summary
4. Exit""")
    
def main():
    image_path = input(f"{Fore.BLUE}Enter the path to the image file: {Fore.RESET}")
    if not os.path.exists(image_path):
        print(f"{Fore.RED}Error: The specified image file does not exist.")
        return
    try:
        image = Image.open(image_path)
    except Exception as e:
        print(f"{Fore.RED}Error: Unable to open image file: {e}")
        return
    basic_caption = get_basic_caption(image)
    print(f"{Fore.YELLOW}Basic Caption: {Style.BRIGHT}{basic_caption}\n")
    if basic_caption.startswith("[Error]"):
        print(f"{Fore.RED}Cannot proceed due to error in caption generation.")
        return

    while True:
        print_menu()
        try:
            choice = int(input(f"{Fore.CYAN}Enter your choice (1-4): {Style.RESET_ALL}"))
        except ValueError:
            print(f"{Fore.RED}Invalid input. Please enter a number between 1 and 4.")
            continue
        if choice == 1:
            caption = truncate(basic_caption, 5)
            print(f"{Fore.GREEN}Caption (5 words): {Style.BRIGHT}{caption}\n")
        elif choice == 2:
            try: 
                prompt_text = basic_caption
                generated = generate_text(prompt_text, max_new_tokens=40)
                description = truncate(generated, 30)
                print(f"{Fore.GREEN}Description (30 words): {Style.BRIGHT}{description}\n")
            except Exception as e:
                print(f"{Fore.RED}Error generating description: {e}") 
        elif choice == 3:
            try:
                prompt_text = basic_caption
                generated = generate_text(prompt_text, max_new_tokens=60)
                summary = truncate(generated, 50)
                print(f"{Fore.GREEN}Summary (50 words): {Style.BRIGHT}{summary}\n")
            except Exception as e:
                print(f"{Fore.RED}Error generating summary: {e}") 
        elif choice == 4:
            print(f"{Fore.GREEN}Exiting the program. Goodbye!")
            break
        else:
            print(f"{Fore.RED}Invalid choice. Please select a valid option.")

if __name__ == "__main__":
    main()
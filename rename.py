import os
import io
import base64
from openai import OpenAI
from pathlib import Path
from PIL import Image
import pillow_heif
from rich.console import Console
from rich.prompt import Prompt, Confirm
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TimeRemainingColumn
from rich.panel import Panel

# Register HEIF opener for Pillow to handle .heic files
pillow_heif.register_heif_opener()

console = Console()

# Configuration
SUPPORTED_NATIVE = {'.jpg', '.jpeg', '.png'}
SUPPORTED_CONVERT = {'.heic', '.avif', '.webp'}
ALL_SUPPORTED = SUPPORTED_NATIVE.union(SUPPORTED_CONVERT)

def get_base64_image(image_path, convert=False):
    """
    Reads an image and returns its Base64 string.
    If convert=True, converts it to a JPEG in memory first.
    """
    if convert:
        with Image.open(image_path) as img:
            rgb_im = img.convert('RGB')
            buffer = io.BytesIO()
            rgb_im.save(buffer, format="JPEG")
            return base64.b64encode(buffer.getvalue()).decode('utf-8')
    else:
        with open(image_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode('utf-8')

def convert_and_save_jpg(original_path, new_name):
    """
    Converts a non-JPG image and saves it to the new destination.
    Returns the new file path.
    """
    directory = original_path.parent
    new_filepath = directory / f"{new_name}.jpg"
    
    with Image.open(original_path) as img:
        rgb_im = img.convert('RGB')
        rgb_im.save(new_filepath, format="JPEG")
        
    return new_filepath

def get_ai_filename(base64_img, gateway_url, api_key, model_name):
    """
    Calls the Vercel AI Gateway to generate a descriptive filename.
    """
    client = OpenAI(
        api_key=api_key,
        base_url=gateway_url
    )
    
    prompt = (
        "Describe this image in 2 to 5 words to be used as a filename. "
        "Use only lowercase alphanumeric characters and hyphens instead of spaces. "
        "Do not include any file extensions. Return ONLY the final filename string."
    )
    
    try:
        completion = client.chat.completions.create(
            model=model_name,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{base64_img}",
                                "detail": "auto"
                            }
                        }
                    ]
                }
            ],
            max_tokens=30,
            temperature=0.3,
            stream=False
        )
        
        # Extract the content and clean it up just in case
        filename = completion.choices[0].message.content.strip()
        
        # Extra cleanup: remove spaces and enforce lowercase
        filename = filename.replace(' ', '-').lower()
        # Remove any stray extensions if the AI ignored the prompt
        if '.' in filename:
            filename = filename.rsplit('.', 1)[0]
            
        return filename
    except Exception as e:
        console.print(f"[bold red]API Error:[/bold red] {e}")
        return None

def main():
    console.print(Panel.fit("[bold cyan]🤖 AI Intelligent Image Renamer[/bold cyan]\n"
                            "Uses Vercel AI Gateway & zai/glm-4.7 to analyze and rename images.", 
                            border_style="cyan"))

    # Interactive Prompts
    target_dir = Prompt.ask("[yellow]Enter the directory containing your images[/yellow]", default=".")
    gateway_url = Prompt.ask("[yellow]Enter your Vercel AI Gateway Base URL[/yellow]", default="https://ai-gateway.vercel.sh/v1")
    api_key = Prompt.ask("[yellow]Enter your API Key[/yellow]", password=True)
    model_name = Prompt.ask("[yellow]Enter the model name[/yellow]", default="zai/glm-4.7")
    delete_originals = Confirm.ask("[yellow]Delete original files after format conversion (HEIC/WebP/AVIF)?[/yellow]", default=True)

    path = Path(target_dir)
    
    if not path.is_dir():
        console.print("[bold red]Error:[/bold red] The specified directory does not exist.")
        return

    # Gather images
    images = [f for f in path.iterdir() if f.is_file() and f.suffix.lower() in ALL_SUPPORTED]
    
    if not images:
        console.print("[bold yellow]No supported images found in the directory.[/bold yellow]")
        return

    console.print(f"\n[bold green]Found {len(images)} images.[/bold green] Starting processing...\n")

    # Processing Loop with Rich Progress Bar
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        "[progress.percentage]{task.percentage:>3.0f}%",
        TimeRemainingColumn(),
        console=console,
    ) as progress:
        
        task = progress.add_task("[cyan]Analyzing and Renaming...", total=len(images))
        
        for img_path in images:
            ext = img_path.suffix.lower()
            needs_conversion = ext in SUPPORTED_CONVERT
            
            progress.update(task, description=f"[cyan]Analyzing {img_path.name}...")
            
            # 1. Get Base64 Payload (convert in-memory if needed for the API)
            b64_img = get_base64_image(img_path, convert=needs_conversion)
            
            # 2. Get AI Name
            new_name = get_ai_filename(b64_img, gateway_url, api_key, model_name)
            
            if not new_name:
                progress.console.print(f"[red]Failed to get name for {img_path.name}. Skipping.[/red]")
                progress.advance(task)
                continue

            # 3. Handle File System Operations
            try:
                if needs_conversion:
                    # Convert to JPG on disk and save with new name
                    new_filepath = convert_and_save_jpg(img_path, new_name)
                    if delete_originals:
                        img_path.unlink() # Delete the original HEIC/WebP
                    progress.console.print(f"[green]Converted & Renamed:[/green] {img_path.name} ➔ {new_filepath.name}")
                else:
                    # Just rename native JPG/PNG files
                    new_filepath = path / f"{new_name}{ext}"
                    
                    # Handle naming collisions
                    counter = 1
                    while new_filepath.exists():
                        new_filepath = path / f"{new_name}-{counter}{ext}"
                        counter += 1
                        
                    img_path.rename(new_filepath)
                    progress.console.print(f"[green]Renamed:[/green] {img_path.name} ➔ {new_filepath.name}")
                    
            except Exception as e:
                progress.console.print(f"[red]Failed to modify filesystem for {img_path.name}: {e}[/red]")
                
            progress.advance(task)

    console.print("\n[bold green]✅ All images processed successfully![/bold green]")

if __name__ == "__main__":
    main()
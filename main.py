from fastapi import FastAPI,UploadFile,File,HTTPException
from PIL import Image,UnidentifiedImageError
from torchvision import transforms
import torch 
import io
from fastapi.responses import FileResponse


from model import FireCNN

app =FastAPI(title="Fireline -CCN")

device=torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

model=FireCNN().to(device)

model.load_state_dict(
    torch.load(
        "models/fire_cnn.pth",
        map_location=device,
        weights_only=True
    )
)

model.eval(

)

transform=transforms.Compose([
    transforms.Resize((128,128)),
    transforms.ToTensor()
])

classes=["fire","nofire"]

@app.get("/")
def home():
    return FileResponse("index.html")

@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    if file.content_type not in [
        "image/jpeg",
        "image/png",
        "image/webp"
    ]:
        raise HTTPException(
            status_code=400,
            detail="Upload a JPEG, PNG or WebP image"
        )

    try:
        contents = await file.read()

        image = Image.open(
            io.BytesIO(contents)
        ).convert("RGB")

        image_tensor = transform(image)
        image_tensor = image_tensor.unsqueeze(0).to(device)

        with torch.inference_mode():

            outputs = model(image_tensor)

            probabilities = torch.softmax(
                outputs,
                dim=1
            )[0]

            predicted_index = probabilities.argmax().item()

        prediction = classes[predicted_index]
        confidence = probabilities[predicted_index].item()

        return {
            "prediction": prediction,
            "confidence": round(confidence * 100, 2),
            "device": str(device)
        }

    except (UnidentifiedImageError, OSError):
        raise HTTPException(
            status_code=400,
            detail="Invalid image file"
        )


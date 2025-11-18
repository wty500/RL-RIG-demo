import pandas as pd
import zipfile
import os

def create_image_zip():
    # Path to the CSV file containing image paths
    csv_path = '/home/bingxing2/home/scx7ky6/xxx/LAION-SG/flux_dataset/testmetadata.csv'
    
    # Read the CSV file
    df = pd.read_csv(csv_path)
    
    # Check if 'real_image' column exists
    if 'real_image' not in df.columns:
        print("Error: 'real_image' column not found in the CSV file")
        return
    
    # Output ZIP file path
    output_zip = '/home/bingxing2/home/scx7ky6/xxx/LAION-SG/images.zip'
    
    # Create a ZIP archive
    with zipfile.ZipFile(output_zip, 'w', zipfile.ZIP_DEFLATED) as zipf:
        # Track counts for reporting
        total_images = 0
        failed_images = 0
        
        # Process each image path
        for img_path in df['real_image']:
            img_path = "/home/bingxing2/home/scx7ky6/xxx/LAION-SG/flux_dataset/" + img_path
            if os.path.exists(img_path):
                # Add file to zip with just the filename as the archive name
                zipf.write(img_path, os.path.basename(img_path))
                total_images += 1
            else:
                print(f"Warning: Image not found at {img_path}")
                failed_images += 1
    
    print(f"ZIP file created at {output_zip}")
    print(f"Total images added: {total_images}")
    print(f"Images not found: {failed_images}")

if __name__ == "__main__":
    create_image_zip()
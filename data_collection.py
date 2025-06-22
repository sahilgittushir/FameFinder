from icrawler.builtin import GoogleImageCrawler
import os

# List of celebrities
celebrities = [
    "MS Dhoni",
    "Virat Kohli",
    "Lionel Messi",
    "Serena Williams",
    "Roger Federer",
    "Tom Cruise",
    "Scarlett Johansson",
    "Sundar Pichai",
    "Barack Obama",
    "Elon Musk"
]

# Output root folder
output_dir = "images"

# Number of images per celebrity
images_per_celeb = 100

# Loop through each celebrity and download images
for celeb in celebrities:
    # Create a directory name from celeb name
    folder_name = celeb.lower().replace(" ", "_")
    save_path = os.path.join(output_dir, folder_name)

    # Create crawler and directory
    os.makedirs(save_path, exist_ok=True)
    print(f"📥 Downloading {images_per_celeb} images for {celeb}...")

    google_crawler = GoogleImageCrawler(
        storage={'root_dir': save_path},
        downloader_threads=4
    )

    # You can tweak keywords to improve results
    search_keywords = f"{celeb} face close up HD"

    google_crawler.crawl(keyword=search_keywords, max_num=images_per_celeb)

print("\n✅ Download completed for all celebrities.")

from pathlib import Path
import numpy as np
import sys
import cv2
import matplotlib.pyplot as plt

segmentation_dir = Path(
    r"C:/Users/jamie/COMP0241_Final_Project_Code/Helios_Segmentation"
)
sys.path.insert(0, str(segmentation_dir))
from seg_helios import method_combined # For the Sun

def get_mask_sample():

    input_dir = segmentation_dir / "Helios"

    # 7th Floor  
    image_name = "WIN_20261130_15_22_01_Pro.jpg"
    # From ground
    #image_name = "WIN_20261130_14_16_49_Pro.jpg"
    # From 2nd floor
    #image_name = "WIN_20261130_15_04_00_Pro.jpg"
    # From 2nd angle
    #image_name = "WIN_20261130_15_04_40_Pro.jpg"
    # From 4th Offset
    #image_name = "WIN_20261130_15_14_12_Pro.jpg"
    # From 4th blurred and slanted
    #image_name = "WIN_20261130_15_15_46_Pro.jpg"
    # From 4th central
    #image_name = "WIN_20261130_15_16_12_Pro.jpg"
    # From 6th patial
    #image_name = "WIN_20261130_15_17_58_Pro.jpg"
    # From 6th partial up
    #image_name = "WIN_20261130_15_18_51_Pro.jpg"
    # 7th close
    #image_name = "WIN_20261130_15_21_00_Pro.jpg"
    # 7 th far 
    #image_name = "WIN_20261130_15_21_59_Pro.jpg"
    # 7th partial
    #image_name = "WIN_20261130_15_22_54_Pro.jpg"
    #image_name = "WIN_20261130_15_19_01_Pro.jpg"
    #image_name = "WIN_20261130_15_18_26_Pro.jpg"
    #image_name = "WIN_20261130_15_20_58_Pro.jpg"
    #image_name = "WIN_20261130_14_23_49_Pro.jpg"
    
    image_path = input_dir / image_name


    output_dir = segmentation_dir / "masks_ja"
    output_dir.mkdir(parents=True, exist_ok=True)

    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    # method_combined is a function from the seg_helios module that 
    # performs segmentation on the input image and returns a mask.
    mask = method_combined(image)


    #output_path = output_dir / f"{image_path.stem}.png"
    # if not cv2.imwrite(str(output_path), mask):
    #     raise OSError(f"Could not save mask: {output_path}")

    # print(f"Mask saved to: {output_path}")

    return mask

def get_mask_stats(mask):
    if mask is None:
        raise ValueError("Mask is None. Please provide a valid mask.")

    # Calculate the fraction of the mask that is non-zero (i.e., the area covered by the mask)
    frac = (mask > 0).mean()
    return frac


def get_centroid_from_mass(mask):
    if mask is None:
        raise ValueError("Mask is None. Please provide a valid mask.")

    moments = cv2.moments(mask, binaryImage=True)
    if moments["m00"] == 0:
        raise ValueError("Mask contains no white pixels.")

    cx = moments["m10"] / moments["m00"]
    cy = moments["m01"] / moments["m00"]
    return cx, cy

def get_centroid_from_coords(mask):
    if mask is None:
        raise ValueError("Mask is None. Please provide a valid mask.")

    # Find the coordinates of the top-left and bottom-right corners of the bounding box
    coords = np.where(mask > 0)
    if len(coords[0]) == 0:
        raise ValueError("Mask contains no white pixels.")

    y_min, y_max = coords[0].min(), coords[0].max()
    x_min, x_max = coords[1].min(), coords[1].max()

    return (x_min+x_max)/2, (y_min+y_max)/2


def get_centroid_from_ellipse(mask, border_margin=3):
    if mask is None:
        raise ValueError("Mask is None. Please provide a valid mask.")

    binary = (mask > 0).astype("uint8")
    contours, _ = cv2.findContours(
        binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    if not contours:
        raise ValueError("Mask contains no white pixels.")

    points = max(contours, key=cv2.contourArea)[:, 0, :]
    height, width = mask.shape[:2]
    inside_frame = (
        (points[:, 0] > border_margin)
        & (points[:, 0] < width - 1 - border_margin)
        & (points[:, 1] > border_margin)
        & (points[:, 1] < height - 1 - border_margin)
    )
    points = points[inside_frame]
    if len(points) < 5:
        raise ValueError("Not enough mask-boundary points to fit an ellipse.")

    return cv2.fitEllipse(points.astype("float32").reshape(-1, 1, 2))


def main():
    mask = get_mask_sample()
    cx, cy = get_centroid_from_mass(mask)
    mx, my = get_centroid_from_coords(mask)
    ellipse, axes, angle = get_centroid_from_ellipse(mask)
    ellipse_cx, ellipse_cy = ellipse

    print(f"Mask centre of mass: x={cx:.1f}, y={cy:.1f}")
    print(f"Mask centre of mass (from coordinates): x={mx:.1f}, y={my:.1f}")
    print(f"Fitted ellipse centre: x={ellipse_cx:.1f}, y={ellipse_cy:.1f}")
    plt.imshow(mask, cmap="gray", vmin=0, vmax=255)
    plt.scatter(cx, cy, color="red", marker="x", s=80)
    plt.scatter(mx, my, color="blue", marker="o", s=80)
    plt.scatter(ellipse_cx, ellipse_cy, color="yellow", marker="+", s=100)
    plt.title("Helios mask")
    plt.axis("off")
    plt.show()



    
if __name__ == "__main__":
    main()
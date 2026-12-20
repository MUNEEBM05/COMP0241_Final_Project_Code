




-------------------------------------------------------------------------
-------------------------------------------------------------------------
Task 2 C - Stereo Depth -------------------------------------------------
-------------------------------------------------------------------------
Output and Analysis:
task2/t_2_c_helios_pairs/
box_z.csv
box_z.xlsx


Process all Image Pairs ------------------------------------------------
takes all pairs in left/right folders, calibrates (intrinsic and extrinsic) with calibration file. Isolates a box region (consistent with the centre of helios). Using disparity determines the 
TODO

Output, task2/t_2_c_helios_pairs/box_z.csv, produces 

From: 
COMP0241_Final_Project_Code
Call:
python task2\t_2_c_height_stereo.py data\stereo\long_stereo\sun_pairs\left data\stereo\long_stereo\sun_pairs\right calib=data\stereo\long_stereo\calibration\stereo_calibration.npz x0=650 x1=820 y0=290 y1=480  n=10 nogui out=task2\t_2_c_helios_pairs\box_z.csv

"C:\Users\jamie\COMP0241_Final_Project_Code/data/stereo\long_stereo/sun_pairs\left\pair_20.jpg"

"C:\Users\jamie\COMP0241_Final_Project_Code\data\stereo\long_stereo\calibration\stereo_calibration.npz"

python task2\t_2_c_height_stereo.py 
data\stereo\long_stereo\sun_pairs\left 
data\stereo\long_stereo\sun_pairs\right
calib=data\stereo\long_stereo\calibration\stereo_calibration.npz x0=650 x1=820 y0=290 y1=480
n=10 nogui 
out=task2\t_2_c_helios_pairs\box_z.csv

Process Single Image Pair with GUI ------------------------------------------------
Process single pair. Includes GUI by default. Otherwise as per 'Process all Image Pairs'

From: 
COMP0241_Final_Project_Code
Call:
python task2\t_2_c_height_stereo.py  data\stereo\long_stereo\sun_pairs\left data\stereo\long_stereo\sun_pairs\right calib=data\stereo\long_stereo\calibration\stereo_calibration.npz pair=51 x0=650 x1=820 y0=290 y1=480 

/t_2_c_height_stereo.py 
task2/t_2_c_helios_pairs/left 
task2/t_2_c_helios_pairs/right 
calib=task2/t_2_c_helios_pairs/stereo_calibration.npz 
pair=51 
x0=650 x1=820 y0=290 y1=480 


-------------------------------------------------------------------------
Task 2 C - LIDAR Depth -------------------------------------------------
-------------------------------------------------------------------------

ISOLATE CLOUD PPOINT COMPONENTS ----------------------------------------
# PCD 01 --------------------------------
# Isolate Wall Z ------------------------
# Isolate Wall Z ------------------------
python task2/t_2_c_lidar_utils_box_ja.py task2\t_2_c_lidar_raw\capture_20261209_122424.pcd 12 20 -3.9 -2 -8 5 task2\t_2_c_lidar_box\helios_wall_z_20261209_122424_01.pcd
# Isolate Wall Y ------------------------
python task2/t_2_c_lidar_utils_box_ja.py task2\t_2_c_lidar_raw\capture_20261209_122424.pcd 15 25 -2 8 -9 -8 task2\t_2_c_lidar_box\helios_wall_y_20261209_122424_01.pcd
# Isolate Sphere ------------------------------------
python task2/t_2_c_lidar_utils_box_ja.py task2\t_2_c_lidar_raw\capture_20261209_122424.pcd 20 25 -4.5 6 -4 3 task2\t_2_c_lidar_box\helios_sphere_20261209_122424_01.pcd


From: 
COMP0241_Final_Project_Code
Call:
python task2/t_2_c_lidar_utils_box_ja.py task2\t_2_c_lidar_raw\capture_20261209_122424.pcd 12 20 -3.9 -2 -8 5 task2\t_2_c_lidar_box\helios_wall_z_20261209_122424_01.pcd

python task2/t_2_c_lidar_utils_box_ja.py 
task2\t_2_c_lidar_raw\capture_20261209_122424.pcd
12 20 -3.9 -2 -8 5 
task2\t_2_c_lidar_box\helios_wall_z_20261209_122424_01.pcd




Process for Depth ----------------------------------------
From: 
COMP0241_Final_Project_Code
Call:
python task2/t_2_c_height_lidar.py task2\t_2_c_lidar_box\helios_wall_y_20261209_122424_01.pcd task2\t_2_c_lidar_box\helios_wall_z_20261209_122424_01.pcd task2\t_2_c_lidar_box\helios_sphere_20261209_122424_01.pcd


python task2/t_2_c_height_lidar.py 
task2\t_2_c_lidar_box\helios_wall_y_20261209_122424_01.pcd 
task2\t_2_c_lidar_box\helios_wall_z_20261209_122424_01.pcd 
task2\t_2_c_lidar_box\helios_sphere_20261209_122424_01.pcd








-------------------------------------------------------------------------
TASK 4 A - 
-------------------------------------------------------------------------

Isolate Helios ----------------------------------------------------------
From: 
COMP0241_Final_Project_Code
Call:


python task2\t_2_c_lidar_utils_box_ja.py data\lidar\t_4_a_lidar_raw_mw\lidar_floor6_02.las 15 19 -5 6 -5 4 task4\t_4_a_lidar_box\helios_F6_side_01.pcd


python task2\t_2_c_lidar_utils_box_ja.py 
data\lidar\t_4_a_lidar_raw_mw\lidar_floor6_02.las 
15 19 -5 6 -5 4 
task4\t_4_a_lidar_box\helios_F6_side_01.pcd



Radial Slices and Best fit circles  --------------------------------------

From: 
COMP0241_Final_Project_Code
Call:

python task4\t_4_a_create_slices_radial.py task4\t_4_a_lidar_box\helios_F6_side_01.pcd 0.01 180 task4\t_4_a_slices\radial_slice.pcd task4\t_4_a_curves\best_fit_radial_circles.csv


python 
task4\t_4_a_create_slices_radial.py 
task4\t_4_a_lidar_box\helios_F6_side_01.pcd 
0.01 180 
task4\t_4_a_slices\radial_slice.pcd 
task4\t_4_a_curves\best_fit_radial_circles.csv



View a Slice ---------------------------------------
From: 
COMP0241_Final_Project_Code
Call:
python task4\t_4_a_view_pcd.py task4\t_4_a_slices\radial_slice_0.pcd


Best fit ellipse for varying radii ----------------------------
From: 
COMP0241_Final_Project_Code
Call:
python  task4\t_4_a_plot_latitude.py task4\t_4_a_curves\best_fit_radial_circles.csv



task4/t_4_a_curves/best_fit_radial_circles.csv


-------------------------------------------------------------------------

-------------------------------------------------------------------------

-------------------------------------------------------------------------

-------------------------------------------------------------------------

-------------------------------------------------------------------------

-------------------------------------------------------------------------

-------------------------------------------------------------------------
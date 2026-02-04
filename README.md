# diverse-and-stable-grasp
This repository shares the code to replicate results from the paper **Synthesizing Diverse and Physically Stable Grasps with Arbitrary Hand Structures using Differentiable Force Closure Estimation** [[arxiv](https://arxiv.org/abs/2104.09194)] [[project](https://sites.google.com/view/ral2021-grasp/home)]

We tested our code with `Python 3.8`, `PyTorch 1.9` and `CUDA 11.1`. However, the code should work with any recent version of PyTorch. 

## Dependencies
* Numpy
* Trimesh
* Plotly
* PyTorch
* [manopth](https://github.com/hassony2/manopth)

## Download data
* Signup and download the license-protected hand model file `MANO_RIGHT.pkl` from [http://mano.is.tue.mpg.de] and place it in `data/mano/`. 
* Download DeepSDF model weights and other related files from [Google Drive](https://drive.google.com/file/d/1GtH07I_4OtpCC_vzFUihRZJHsoj3KtHN/view?usp=sharing) and extract into `data/`

## Run
Run `python synthesis.py` to run our grasp synthesis algorithm with 1024 parallel syntheses, a MANO hand, and spheres with random radius. Synthesized examples that satisfy the constraints in Eq. 11 are stored in `synthesis/`. The demo code `synthesis.py` supports the following arguments: 
* `--batch_size`: number of parallel syntheses. Default: `1024`
* `--n_contact`: number of contact points. Default: `5`
* `--max_physics`: number of optimization steps. Default: `10000`
* `--max_refine`: number of refinement steps. Set to `0` to turn off refinement. Default: `1000`
* `--hand_model`: choice of `['mano', 'mano_fingertip']`. Default: `'mano'`
* `--obj_model`: choice of `['bottle', 'sphere']`. Default: `'bottle'`
* `--langevin_probability`: chance of choosing Langevin dynamics over contact point sampling in optimization steps. Default: `0.85`
* `--hprior_weight`: weight of $E_\mathrm{prior}$. Default: `1`
* `--noise_size`: size of noise used in Langevin dynamics. Default: `0.1`
* `--mano_path`: path to MANO parameters. Default: `'data/mano'`
* `--output_dir`: path to store synthesis results. Default: `'synthesis'`

## URDF Hand (新增)
本仓库已扩展支持 URDF 灵巧手点云与抓取生成。

### 新增/扩展参数
* `--hand_model`: 新增 `'urdf'`
* `--urdf_path`: URDF 文件路径
* `--urdf_package_map`: `package://` 映射（格式：`name=path,name2=path2`）
* `--urdf_scale`: URDF 全局缩放（默认 `1.0`）
* `--urdf_init_z_offset`: 初始 Z 偏移，避免手在物体内部
* `--obj_scale`: 球体半径缩放（仅 sphere）
* `--pc_points_per_link`: 每个 link 点云采样数（默认 `512`）
* `--pc_output_formats`: 点云导出格式（`npz,ply`）
* `--pc_output_dir`: 点云输出目录
* `--pc_viz`: 是否输出 HTML 可视化
* `--th_force_closure` / `--th_penetration` / `--th_surface_distance`: 判定阈值
* `--log_interval`: 日志输出间隔
* `--penetration_reduce`: 穿透惩罚聚合方式（`mean/max/mean_max/sum`）
* `--penetration_weight`: 穿透惩罚权重
* `--exclude_links_json`: JSON 文件，指定要剔除的 link（如传感器）

### 运行命令（URDF）
```bash
python synthesis.py --hand_model urdf --urdf_init_z_offset 0.05 --batch_size 4096 --max_physics 2000 --max_refine 0 \
  --penetration_reduce max --penetration_weight 20 --th_force_closure 0.5 --th_penetration 0.002 --th_surface_distance 0.13 \
  --log_interval 5 --obj_scale 0.2 --exclude_links_json exclude_links.json --urdf_scale 1.0 --n_contact 8
```

### 传感器 link 剔除示例（exclude_links.json）
```json
[
  "palm_force_sensor",
  "thumb_force_sensor_1",
  "thumb_force_sensor_2",
  "thumb_force_sensor_3",
  "thumb_force_sensor_4",
  "index_force_sensor_1",
  "index_force_sensor_2",
  "index_force_sensor_3",
  "middle_force_sensor_1",
  "middle_force_sensor_2",
  "middle_force_sensor_3",
  "ring_force_sensor_1",
  "ring_force_sensor_2",
  "ring_force_sensor_3",
  "little_force_sensor_1",
  "little_force_sensor_2",
  "little_force_sensor_3"
]
```

### 点云快速可视化脚本
```bash
python visualize_hand_pointcloud.py --urdf_scale 1.0
```

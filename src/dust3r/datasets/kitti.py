import os.path as osp
import os
import sys
import itertools

sys.path.append(osp.join(osp.dirname(__file__), "..", ".."))
import cv2
import numpy as np

from dust3r.datasets.base.base_multiview_dataset import BaseMultiViewDataset
from dust3r.utils.image import imread_cv2


class Kitti_Multi(BaseMultiViewDataset):
    def __init__(self, *args, split, ROOT, **kwargs):
        self.ROOT = ROOT
        self.video = True
        self.max_interval = 20
        self.is_metric = False
        super().__init__(*args, **kwargs)

        self.img_folder = 'image_gathered'
        self.depth_folder = 'groundtruth_depth_gathered'
        self.pose_folder = 'pose_gathered'

        self.loaded_data = self._load_data()

    def _load_data(self):

        self.image_path = os.path.join(self.ROOT, self.img_folder)

        self.all_scenes = sorted(
            [f for f in os.listdir(self.image_path) if os.path.isdir(osp.join(self.image_path, f))]
        )

        # subscenes = []
        
        # for scene in self.all_scenes:
        #     # not empty
        #     subscenes.extend(
        #         [
        #             osp.join(scene, f)
        #             for f in os.listdir(osp.join(self.image_path, scene))
        #             if os.path.isdir(osp.join(self.image_path, scene, f))
        #             and len(os.listdir(osp.join(self.ROOT, scene, f))) > 0
        #         ]
        #     )

        print(f"self.all_scenes: {self.all_scenes}")

        offset = 0
        scenes = []
        sceneids = []
        images = []
        scene_img_list = []
        start_img_ids = []
        j = 0

        for scene_idx, scene in enumerate(self.all_scenes):

            rgb_paths = sorted(
                [
                    f
                    for f in os.listdir(os.path.join(self.ROOT, self.img_folder, scene))
                    if f.endswith(".png")
                ]
            )
            assert len(rgb_paths) > 0, f"{scene_dir} is empty."
            num_imgs = len(rgb_paths)
            cut_off = (
                self.num_views if not self.allow_repeat else max(self.num_views // 3, 3)
            )

            if num_imgs < cut_off:
                print(f"Skipping {scene}")
                continue

            img_ids = list(np.arange(num_imgs) + offset)
            start_img_ids_ = img_ids[: num_imgs - cut_off + 1]

            scenes.append(scene)
            scene_img_list.append(img_ids)
            sceneids.extend([j] * num_imgs)
            images.extend(rgb_paths)
            start_img_ids.extend(start_img_ids_)
            offset += num_imgs
            j += 1

        self.scenes = scenes
        self.sceneids = sceneids
        self.images = images
        self.start_img_ids = start_img_ids
        self.scene_img_list = scene_img_list

    def __len__(self):
        return len(self.start_img_ids)

    def get_image_num(self):
        return len(self.images)

    def _get_views(self, idx, resolution, rng, num_views):
        start_id = self.start_img_ids[idx]
        scene_id = self.sceneids[start_id]
        all_image_ids = self.scene_img_list[scene_id]
        pos, ordered_video = self.get_seq_from_start_id(
            num_views,
            start_id,
            all_image_ids,
            rng,
            max_interval=self.max_interval,
            block_shuffle=25,
        )
        image_idxs = np.array(all_image_ids)[pos]
        views = []
        for view_idx in image_idxs:
            scene_id = self.sceneids[view_idx]
            # scene_dir = osp.join(self.ROOT, self.scenes[scene_id])

            rgb_path = self.images[view_idx]
            # remove '.color.png'
            basename = rgb_path[:-10]

            
            rgb_image = imread_cv2(
                osp.join(self.ROOT, self.img_folder, self.scenes[scene_id], rgb_path), cv2.IMREAD_COLOR
            )

            depthmap = imread_cv2(
                osp.join(self.ROOT, self.depth_folder, self.scenes[scene_id], rgb_path), cv2.IMREAD_UNCHANGED)
            # depthmap[~np.isfinite(depthmap)] = 0  # invalid

            depthmap[depthmap == 65535] = 0
            depthmap = np.nan_to_num(depthmap.astype(np.float32), 0.0) / 1000.0
            depthmap[depthmap > 10] = 0
            depthmap[depthmap < 1e-3] = 0

            # sky_mask = (
            #     cv2.imread(
            #         osp.join(scene_dir, "sky_mask", rgb_path), cv2.IMREAD_UNCHANGED
            #     )
            #     >= 127
            # )
            # outlier_mask = cv2.imread(
            #     osp.join(scene_dir, "outlier_mask", rgb_path), cv2.IMREAD_UNCHANGED
            # )
            # depthmap[sky_mask] = -1.0
            # depthmap[outlier_mask >= 127] = 0.0

            # depthmap = np.nan_to_num(depthmap, nan=0, posinf=0, neginf=0)
            # threshold = (
            #     np.percentile(depthmap[depthmap > 0], 98)
            #     if depthmap[depthmap > 0].size > 0
            #     else 0
            # )
            # depthmap[depthmap > threshold] = 0.0


            pose_path = osp.join(self.ROOT, self.pose_folder, self.scenes[scene_id], rgb_path.split(".")[0] + ".txt")
            camera_pose = np.loadtxt(pose_path)
            # intrinsics = cam_file["intrinsic"].astype(np.float32)
            fx, fy, cx, cy = 721, 721, 596, 150
            intrinsics = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)
    
            # camera_pose = cam_file["pose"].astype(np.float32)

            rgb_image, depthmap, intrinsics = self._crop_resize_if_necessary(
                rgb_image, depthmap, intrinsics, resolution, rng=rng, info=view_idx
            )

            if self.train_mode:
                pose_intr_depth_mask = self.get_pose_intr_depth_masks()            
                pose_mask = pose_intr_depth_mask[0]
                intr_mask = pose_intr_depth_mask[1]
                depth_mask = pose_intr_depth_mask[2]

            else:
                pose_mask=False
                intr_mask=False
                depth_mask=False

            views.append(
                dict(
                    img=rgb_image,
                    depthmap=depthmap.astype(np.float32),
                    camera_pose=camera_pose.astype(np.float32),
                    camera_intrinsics=intrinsics.astype(np.float32),
                    dataset="kitti",
                    label=self.scenes[scene_id] + "_" + rgb_path,
                    instance=osp.join(self.ROOT, "rgb", rgb_path),
                    is_metric=self.is_metric,
                    is_video=ordered_video,
                    quantile=np.array(0.9, dtype=np.float32),
                    img_mask=True,
                    ray_mask=False,
                    pose_mask=pose_mask,
                    intr_mask=intr_mask,
                    depth_mask=depth_mask,
                    camera_only=False,
                    depth_only=False,
                    single_view=False,
                    reset=False,
                )
            )
        return views

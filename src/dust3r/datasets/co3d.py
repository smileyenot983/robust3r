import os.path as osp
import json
import itertools
from collections import deque
import sys

sys.path.append(osp.join(osp.dirname(__file__), "..", ".."))
import cv2
import numpy as np
import time

from dust3r.datasets.base.base_multiview_dataset import BaseMultiViewDataset
from dust3r.utils.image import imread_cv2


class Co3d_Multi(BaseMultiViewDataset):
    def __init__(
        self,
        mask_bg="rand",
        ignored_scenes_path=None,
        max_scene_retries=200,
        *args,
        ROOT,
        **kwargs,
    ):
        self.ROOT = ROOT
        super().__init__(*args, **kwargs)
        assert mask_bg in (True, False, "rand")
        self.mask_bg = mask_bg
        self.ignored_scenes_path = ignored_scenes_path
        self.max_scene_retries = int(max_scene_retries)
        if self.max_scene_retries < 1:
            raise ValueError("max_scene_retries must be >= 1")
        self.is_metric = False
        self.dataset_label = "Co3d_v2"

        # load all scenes
        with open(osp.join(self.ROOT, f"selected_seqs_{self.split}.json"), "r") as f:
            self.scenes = json.load(f)
            self.scenes = {k: v for k, v in self.scenes.items() if len(v) > 0}
            self.scenes = {
                (k, k2): v2 for k, v in self.scenes.items() for k2, v2 in v.items()
            }
        ignored_scenes = self._load_ignored_scenes(ignored_scenes_path)
        if ignored_scenes:
            before = len(self.scenes)
            self.scenes = {
                scene: values
                for scene, values in self.scenes.items()
                if scene not in ignored_scenes
            }
            removed = before - len(self.scenes)
            print(
                "CO3D ignored scenes: "
                f"loaded={len(ignored_scenes)} removed={removed} "
                f"remaining={len(self.scenes)} path={ignored_scenes_path}"
            )
        self.scene_list = list(self.scenes.keys())
        cut_off = (
            self.num_views if not self.allow_repeat else max(self.num_views // 3, 3)
        )
        self.cut_off = cut_off
        self.all_ref_imgs = [
            (key, value)
            for key, values in self.scenes.items()
            for value in values[: max(0, len(values) - cut_off + 1)]
        ]
        self.invalidate = {scene: {} for scene in self.scene_list}
        self.invalid_scenes = {scene: False for scene in self.scene_list}

    def _load_ignored_scenes(self, ignored_scenes_path):
        if ignored_scenes_path is None:
            return set()
        if not osp.exists(ignored_scenes_path):
            raise FileNotFoundError(
                f"CO3D ignored scenes file not found: {ignored_scenes_path}"
            )

        ignored_scenes = set()
        with open(ignored_scenes_path, "r") as f:
            for line_no, line in enumerate(f, start=1):
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split("/")
                if len(parts) != 2 or not all(parts):
                    raise ValueError(
                        "CO3D ignored scenes entries must be 'category/instance'; "
                        f"got {line!r} at {ignored_scenes_path}:{line_no}"
                    )
                ignored_scenes.add((parts[0], parts[1]))
        return ignored_scenes

    def _format_invalid_scene_error(self, scene_info, resolution, attempts):
        invalid_count = sum(self.invalid_scenes.values())
        return (
            "CO3D exceeded scene retries while sampling views: "
            f"scene={scene_info[0]}/{scene_info[1]} "
            f"resolution={resolution} cut_off={self.cut_off} "
            f"invalid_scenes={invalid_count}/{len(self.invalid_scenes)} "
            f"attempts={attempts} max_scene_retries={self.max_scene_retries} "
            f"ignored_scenes_path={self.ignored_scenes_path}"
        )

    def _mark_invalid_scene(self, scene_info, resolution, reason, mask_bg=None):
        self.invalid_scenes[scene_info] = True
        image_pool = self.scenes[scene_info]
        invalid_images = 0
        if resolution in self.invalidate[scene_info]:
            invalid_images = sum(self.invalidate[scene_info][resolution])
        remaining = len(image_pool) - invalid_images
        mask_info = "" if mask_bg is None else f" mask_bg={mask_bg}"
        print(
            "Invalid scene! "
            f"scene={scene_info[0]}/{scene_info[1]} "
            f"reason={reason} resolution={resolution}{mask_info} "
            f"raw_frames={len(image_pool)} invalid_images={invalid_images} "
            f"remaining={remaining} cut_off={self.cut_off}"
        )

    def __len__(self):
        return len(self.all_ref_imgs)

    def _get_metadatapath(self, obj, instance, view_idx):
        return osp.join(self.ROOT, obj, instance, "images", f"frame{view_idx:06n}.npz")

    def _get_impath(self, obj, instance, view_idx):
        return osp.join(self.ROOT, obj, instance, "images", f"frame{view_idx:06n}.jpg")

    def _get_depthpath(self, obj, instance, view_idx):
        return osp.join(
            self.ROOT, obj, instance, "depths", f"frame{view_idx:06n}.jpg.geometric.png"
        )

    def _get_maskpath(self, obj, instance, view_idx):
        return osp.join(self.ROOT, obj, instance, "masks", f"frame{view_idx:06n}.png")

    def _read_depthmap(self, depthpath, input_metadata):
        depthmap = imread_cv2(depthpath, cv2.IMREAD_UNCHANGED)
        depthmap = (depthmap.astype(np.float32) / 65535) * np.nan_to_num(
            input_metadata["maximum_depth"]
        )
        return depthmap

    def _get_views(self, idx, resolution, rng, num_views):
        invalid_seq = True
        scene_info, ref_img_idx = self.all_ref_imgs[idx]
        attempts = 0

        while invalid_seq:
            while self.invalid_scenes[scene_info]:
                attempts += 1
                if attempts > self.max_scene_retries:
                    raise RuntimeError(
                        self._format_invalid_scene_error(
                            scene_info, resolution, attempts
                        )
                    )
                idx = rng.integers(low=0, high=len(self.all_ref_imgs))
                scene_info, ref_img_idx = self.all_ref_imgs[idx]

            attempts += 1
            if attempts > self.max_scene_retries:
                raise RuntimeError(
                    self._format_invalid_scene_error(scene_info, resolution, attempts)
                )

            obj, instance = scene_info

            image_pool = self.scenes[obj, instance]
            if len(image_pool) < self.cut_off:
                self._mark_invalid_scene(
                    scene_info, resolution, reason="too_few_raw_frames"
                )
                continue

            imgs_idxs, ordered_video = self.get_seq_from_start_id(
                num_views, ref_img_idx, image_pool, rng
            )

            if resolution not in self.invalidate[obj, instance]:  # flag invalid images
                self.invalidate[obj, instance][resolution] = [
                    False for _ in range(len(image_pool))
                ]
            # decide now if we mask the bg
            mask_bg = (self.mask_bg == True) or (
                self.mask_bg == "rand" and rng.choice(2, p=[0.9, 0.1])
            )
            views = []

            imgs_idxs = deque(imgs_idxs)

            while len(imgs_idxs) > 0:  # some images (few) have zero depth
                if (
                    len(image_pool) - sum(self.invalidate[obj, instance][resolution])
                    < self.cut_off
                ):
                    self._mark_invalid_scene(
                        scene_info,
                        resolution,
                        reason="too_few_valid_depth_frames",
                        mask_bg=mask_bg,
                    )
                    invalid_seq = True
                    break

                im_idx = imgs_idxs.pop()
                if self.invalidate[obj, instance][resolution][im_idx]:
                    # search for a valid image
                    ordered_video = False
                    random_direction = 2 * rng.choice(2) - 1
                    for offset in range(1, len(image_pool)):
                        tentative_im_idx = (im_idx + (random_direction * offset)) % len(
                            image_pool
                        )
                        if not self.invalidate[obj, instance][resolution][
                            tentative_im_idx
                        ]:
                            im_idx = tentative_im_idx
                            break
                view_idx = image_pool[im_idx]
                impath = self._get_impath(obj, instance, view_idx)
                depthpath = self._get_depthpath(obj, instance, view_idx)

                # load camera params
                metadata_path = self._get_metadatapath(obj, instance, view_idx)
                input_metadata = np.load(metadata_path)
                camera_pose = input_metadata["camera_pose"].astype(np.float32)
                intrinsics = input_metadata["camera_intrinsics"].astype(np.float32)

                # load image and depth
                rgb_image = imread_cv2(impath)
                depthmap = self._read_depthmap(depthpath, input_metadata)

                if mask_bg:
                    # load object mask
                    maskpath = self._get_maskpath(obj, instance, view_idx)
                    maskmap = imread_cv2(maskpath, cv2.IMREAD_UNCHANGED).astype(
                        np.float32
                    )
                    maskmap = (maskmap / 255.0) > 0.1

                    # update the depthmap with mask
                    depthmap *= maskmap
                rgb_image, depthmap, intrinsics = self._crop_resize_if_necessary(
                    rgb_image, depthmap, intrinsics, resolution, rng=rng, info=impath
                )
                num_valid = (depthmap > 0.0).sum()
                if num_valid == 0:
                    # problem, invalidate image and retry
                    self.invalidate[obj, instance][resolution][im_idx] = True
                    imgs_idxs.append(im_idx)
                    continue

                # generate img mask and raymap mask
                img_mask, ray_mask = self.get_img_and_ray_masks(
                    self.is_metric, len(views), rng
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
                        depthmap=depthmap,
                        camera_pose=camera_pose,
                        camera_intrinsics=intrinsics,
                        dataset=self.dataset_label,
                        label=osp.join(obj, instance),
                        instance=osp.split(impath)[1],
                        is_metric=self.is_metric,
                        is_video=ordered_video,
                        quantile=np.array(0.9, dtype=np.float32),
                        img_mask=img_mask,
                        ray_mask=ray_mask,
                        pose_mask=pose_mask,
                        intr_mask=intr_mask,
                        depth_mask=depth_mask,
                        camera_only=False,
                        depth_only=False,
                        single_view=False,
                        reset=False,
                    )
                )

            if len(views) == num_views and not all(
                [view["instance"] == views[0]["instance"] for view in views]
            ):
                invalid_seq = False
        return views

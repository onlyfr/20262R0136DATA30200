"""파이프라인 기본 설정과 외부 모델별 소스 커밋을 정의한다."""

import copy

MODEL_LOCK = {
    "haptic": {
        "url": "https://github.com/JudyYe/haptic.git",
        "path": "submodules/haptic",
        "commit": "f9362c1bdf2c1ea2bfa695be2d4e6f362371e7df",
    },
    "moge": {
        "url": "https://github.com/microsoft/MoGe.git",
        "path": "submodules/moge",
        "commit": "74fbce054ebed49800de42d0ad0e83495065719a",
    },
    "sam3": {
        "url": "https://github.com/facebookresearch/sam3.git",
        "path": "submodules/sam3",
        "commit": "f1647e8d0c1d280991f4d1b7d974c2704537fe66",
    },
    "sam3d": {
        "url": "https://github.com/facebookresearch/sam-3d-objects.git",
        "path": "submodules/sam3d",
        "commit": "f91db411c50efee93d8db7aeb323885650f6f722",
    },
    "foundationpose": {
        "url": "https://github.com/NVlabs/FoundationPose.git",
        "path": "submodules/foundationpose",
        "commit": "a1b694b83e633c2cb6115b9063d940a687759392",
    },
}


# --config를 지정하면 파일에 명시된 항목을 아래 기본 설정에 재귀적으로 병합한다.
DEFAULT_CONFIG = {
 'seed': 302,
 'device': 'cuda',
 'paths': {'data': 'data',
           'cache': 'cache/current',
           'results': 'results',
           'mano': 'mano_models'},
 'models': {'sam3': {'repo': 'submodules/sam3',
                     'python': 'python',
                     'checkpoint': 'checkpoints/sam3/sam3.pt'},
            'moge': {'repo': 'submodules/moge',
                     'python': 'python',
                     'checkpoint': 'checkpoints/moge/model.pt',
                     'refine_steps': 3},
            'haptic': {'repo': 'submodules/haptic',
                       'python': 'python',
                       'checkpoint': 'checkpoints/haptic/output/release/mix_all/checkpoints/last.ckpt',
                       'model_config': 'checkpoints/haptic/output/release/mix_all/config.yaml',
                       'mean_params': 'checkpoints/haptic/_DATA/data/mano_mean_params.npz',
                       'box_mode': 'box_size_same',
                       'bbox_padding': 1.5},
            'sam3d': {'repo': 'submodules/sam3d',
                      'python': 'python',
                      'checkpoint': 'submodules/sam3d/checkpoints/hf/pipeline.yaml'},
            'foundationpose': {'repo': 'submodules/foundationpose',
                               'python': 'python',
                               'checkpoint': 'submodules/foundationpose/weights',
                               'register_iterations': 5,
                               'orientation_selection': 'temporal',
                               'track_iterations': 2,
                               'minimum_pixels': 30}},
 'optimization': {'batch_frames': 8,
                  'order_sigma_m': 0.010,
                  'order_erosion_px': 2,
                  'scales': {'translation_prior_m': 0.05,
                             'temporal_translation_m': 0.003,
                             'temporal_rotation_matrix': 0.03,
                             'minimum_depth_m': 0.01},
                  'contact': {'activation_distance_m': 0.030,
                              'mask_dilation_radius_px': 1,
                              'attraction_sigma_m': 0.010,
                              'penetration_margin_m': 0.004,  # 접촉 활성 프레임의 깊은 관통에 허용하는 여유 거리
                              'penetration_sigma_m': 0.003,
                              'penetration_vertex_count': 16,
                              'thumb_tip_vertex': 745},
                  'observation_points': 128,  # 물체 배율 적합에 사용하는 프레임당 관측 깊이점 수
                  'surface_points': 512,  # 물체의 화면 밖 투영 및 양의 깊이 벌점에 사용하는 표면 표본 수
                  'observation_long_side': 192,
                  'learning_rate': 0.002,
                  'robust_distance_m': 0.01,
                  'penetration_margin_m': 0.001,  # 전체 손 정점의 일반 관통 항에 허용하는 여유 거리
                  'max_scale_ratio': 2.0,
                  'stages': [{'name': 'rigid',
                              'iterations': 80},
                             {'name': 'joint',
                              'iterations': 120}],
                  'weights': {'object_depth': 1.0,
                              'object_mask': 0.2,
                              'hand_mask': 0.1,
                              'penetration': 1.0,
                              'translation_prior': 0.1,
                              'rotation_prior': 0.01,
                              'pose_prior': 0.01,
                              'temporal': 0.05,
                              'scale_prior': 0.02,
                              'positive_depth': 10.0,
                              'contact_attraction': 1.0,
                              'contact_penetration': 1.0,
                              'front_order': 1.0}}}


def default_config():
    """호출자가 기본 설정을 수정해도 다음 실행에 영향을 주지 않도록 복사본을 반환한다."""
    return copy.deepcopy(DEFAULT_CONFIG)

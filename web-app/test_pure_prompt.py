"""纯 Prompt 模式的单元测试 - TDD Red phase.

测试目标：
1. agent_service.build_replacement_prompt 存在并返回结构化提示词
2. 纯 prompt 模式下 API 调用不包含 bbox_list
"""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch, MagicMock

# 把 web-app 目录加入 sys.path
sys.path.insert(0, str(Path(__file__).parent))


class TestBuildReplacementPrompt(unittest.TestCase):
    """测试 Prompt 构建 Agent。"""

    def test_build_replacement_prompt_exists(self):
        """build_replacement_prompt 函数应该存在于 agent_service 模块中。"""
        from app.services import agent_service
        self.assertTrue(
            hasattr(agent_service, "build_replacement_prompt"),
            "agent_service 应该有 build_replacement_prompt 函数"
        )

    def test_replacement_prompt_contains_key_sections(self):
        """给 VLM 的 system prompt 必须包含空间学/设计学/视觉常识相关的关键章节。"""
        from app.services import agent_service
        # 检查 system prompt 常量存在
        self.assertTrue(
            hasattr(agent_service, "REPLACEMENT_PROMPT_SYSTEM"),
            "agent_service 应该有 REPLACEMENT_PROMPT_SYSTEM 常量"
        )
        sys_prompt = agent_service.REPLACEMENT_PROMPT_SYSTEM
        # 必须包含的关键视觉/空间推理章节
        required_keywords = [
            "透视",           # 透视原理
            "比例",           # 比例关系
            "空间",           # 空间位置
            "参照物",         # 参照物锚定
            "景深",           # 深度感知
            "光源",           # 光照方向
            "背景",           # 背景保护
            "不要",           # 负面约束
        ]
        for kw in required_keywords:
            self.assertIn(kw, sys_prompt, f"system prompt 必须包含关键词「{kw}」以引导视觉常识推理")

    def test_replacement_prompt_instructs_size_via_reference_objects(self):
        """prompt 必须引导 VLM 用参照物描述尺寸（而非像素/百分比坐标）。"""
        from app.services import agent_service
        sys_prompt = agent_service.REPLACEMENT_PROMPT_SYSTEM
        # 应提到用参照物（如餐桌/层高）描述商品大小
        self.assertIn("餐桌", sys_prompt, "应引导用餐桌等参照物描述比例")
        self.assertIn("层高", sys_prompt, "应引导用层高描述悬挂物尺寸")

    def test_prompt_distinguishes_subject_vs_accessories(self):
        """prompt 必须区分旧商品的【主体】与【附件/展开部件】（如扇叶），
        且明确规定附件不作为新商品尺寸依据——防止"按整体轮廓替换导致比例失效"。"""
        from app.services import agent_service
        sys_prompt = agent_service.REPLACEMENT_PROMPT_SYSTEM
        # 主体概念
        self.assertIn("主体", sys_prompt, "应引入【主体】概念")
        # 附件/展开部件概念（用通用表述，不写死特定品类）
        self.assertIn("附件", sys_prompt, "应引入【附件/展开部件】概念")
        self.assertIn("可展开", sys_prompt, "应明确提到可展开/延伸类附件")
        # 关键规则：附件不作为尺寸依据
        self.assertIn("不得作为新商品尺寸", sys_prompt, "应明确附件不作为新商品尺寸依据")
        # 新商品尺寸应以自身比例为准，而非旧商品整体轮廓
        self.assertIn("以旧商品的整体外轮廓", sys_prompt, "应禁止以旧商品整体外轮廓为尺寸基准")


class TestPurePromptModeApiCall(unittest.TestCase):
    """测试纯 Prompt 模式下 API 调用的参数构建。"""

    def test_pure_prompt_mode_no_bbox_list(self):
        """纯 prompt 模式下，传给 API 的 parameters 不应该包含 bbox_list。"""
        from app.core import config
        # 纯 prompt 模式开关应存在
        self.assertTrue(
            hasattr(config.settings, "use_pure_prompt_mode"),
            "config.settings 应该有 use_pure_prompt_mode 属性"
        )

    @patch("app.services.image_service.requests.post")
    def test_call_generation_without_bbox_in_pure_mode(self, mock_post):
        """_call_generation_once 在不传 bbox_list 时，API payload 不应包含 bbox_list 字段。"""
        from app.services.image_service import _call_generation_once

        # 准备 mock 响应
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {
            "output": {"choices": [{"message": {"content": [{"image": "data:image/png;base64,AAAA"}]}}]}
        }
        mock_post.return_value = mock_resp

        # 创建临时测试图片
        import tempfile
        from PIL import Image
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
            tmp_path = f.name
        Image.new("RGB", (64, 64), color="white").save(tmp_path)

        try:
            _call_generation_once(
                image_paths=[tmp_path, tmp_path],
                prompt="测试提示词",
                bbox_list=None,  # 纯 prompt 模式不传 bbox
            )
            # 验证 mock 被调用
            self.assertTrue(mock_post.called, "API 应该被调用")
            call_kwargs = mock_post.call_args
            payload = call_kwargs.kwargs.get("json") or call_kwargs[1].get("json")
            self.assertIsNotNone(payload, "应该传 json payload")
            # 关键断言：parameters 中不应该有 bbox_list
            params = payload.get("parameters", {})
            self.assertNotIn(
                "bbox_list", params,
                "纯 prompt 模式下 parameters 不应包含 bbox_list"
            )
        finally:
            Path(tmp_path).unlink(missing_ok=True)


class TestSpatialCommonSenseConstraint(unittest.TestCase):
    """纯 prompt 模式必须始终附加空间/摄影常识约束。"""

    def test_spatial_common_sense_prompt_exists(self):
        """image_service 必须有 SPATIAL_COMMON_SENSE_PROMPT 常量，且覆盖空间/摄影常识关键词。"""
        from app.services.image_service import SPATIAL_COMMON_SENSE_PROMPT
        required_keywords = ["透视", "比例", "空间", "摄影", "景深", "光影"]
        for kw in required_keywords:
            self.assertIn(kw, SPATIAL_COMMON_SENSE_PROMPT, f"SPATIAL_COMMON_SENSE_PROMPT 必须包含「{kw}」")

    @patch("app.services.image_service.agent_service.build_replacement_prompt")
    @patch("app.services.image_service._call_generation_once")
    def test_pure_mode_prompt_always_appends_spatial_rules(self, mock_call, mock_build):
        """纯 prompt 模式下，最终传给生成模型的 prompt 必须无条件附加空间/摄影常识约束。"""
        from app.services.image_service import generate_image
        import tempfile
        from PIL import Image

        # 创建临时图片：ref / product / 生成结果（用 with 确保句柄关闭，Windows 可删除）
        tmp_paths = []
        for _ in range(3):
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
                tmp_paths.append(f.name)
                Image.new("RGB", (64, 64), color="white").save(f.name)

        mock_build.return_value = "这是一段基础替换提示词"
        mock_call.return_value = Path(tmp_paths[2])  # 生成结果图

        try:
            generate_image(
                ref_path=tmp_paths[0],
                product_path=tmp_paths[1],
                prompt="用户额外要求",
            )
            # 验证传给生成模型的 prompt 必须包含空间/摄影常识约束
            call_prompt = mock_call.call_args[0][1]
            self.assertIn("通用空间与摄影常识约束", call_prompt, "必须强制追加空间常识约束章节")
            self.assertIn("透视", call_prompt)
            self.assertIn("比例", call_prompt)
            self.assertIn("摄影", call_prompt)
            # 验证用户额外要求被正确传给 prompt 构建 Agent
            self.assertEqual(mock_build.call_args[0][2], "用户额外要求", "用户额外要求应传给 build_replacement_prompt")
        finally:
            for p in tmp_paths:
                Path(p).unlink(missing_ok=True)


class TestCameraProfileParam(unittest.TestCase):
    """最终生成 prompt 必须包含固定的模拟拍摄参数。"""

    def test_camera_profile_prompt_exists(self):
        """image_service 必须有 CAMERA_PROFILE_PROMPT 常量，且包含全部模拟参数。"""
        from app.services.image_service import CAMERA_PROFILE_PROMPT
        required = ["5D4", "50mm", "f1.8", "8K", "富士", "CC"]
        for kw in required:
            self.assertIn(kw, CAMERA_PROFILE_PROMPT, f"CAMERA_PROFILE_PROMPT 必须包含「{kw}」")

    @patch("app.services.image_service.agent_service.build_replacement_prompt")
    @patch("app.services.image_service._call_generation_once")
    def test_pure_mode_prompt_always_appends_camera_profile(self, mock_call, mock_build):
        """纯 prompt 模式下，最终传给生成模型的 prompt 必须包含模拟拍摄参数。"""
        from app.services.image_service import generate_image
        import tempfile
        from PIL import Image

        tmp_paths = []
        for _ in range(3):
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
                tmp_paths.append(f.name)
                Image.new("RGB", (64, 64), color="white").save(f.name)

        mock_build.return_value = "基础替换提示词"
        mock_call.return_value = Path(tmp_paths[2])

        try:
            generate_image(ref_path=tmp_paths[0], product_path=tmp_paths[1], prompt="")
            call_prompt = mock_call.call_args[0][1]
            self.assertIn("模拟拍摄参数", call_prompt, "必须强制追加模拟拍摄参数章节")
            self.assertIn("5D4", call_prompt)
            self.assertIn("50mm", call_prompt)
            self.assertIn("f1.8", call_prompt)
            self.assertIn("8K", call_prompt)
            self.assertIn("富士", call_prompt)
            self.assertIn("CC", call_prompt)
        finally:
            for p in tmp_paths:
                Path(p).unlink(missing_ok=True)


class TestDimensionAnchor(unittest.TestCase):
    """最终生成 prompt 必须包含固定的尺寸锚点（不依赖 VLM 随机输出）。"""

    def test_dimension_anchor_prompt_exists(self):
        """image_service 必须有 DIMENSION_ANCHOR_PROMPT 常量，且包含固定锚点。"""
        from app.services.image_service import DIMENSION_ANCHOR_PROMPT
        required = ["尺寸锚点", "1/3", "层高", "画面宽"]
        for kw in required:
            self.assertIn(kw, DIMENSION_ANCHOR_PROMPT, f"DIMENSION_ANCHOR_PROMPT 必须包含「{kw}」")

    @patch("app.services.image_service.agent_service.build_replacement_prompt")
    @patch("app.services.image_service._call_generation_once")
    def test_pure_mode_prompt_always_appends_dimension_anchor(self, mock_call, mock_build):
        """纯 prompt 模式下，最终传给生成模型的 prompt 必须包含固定尺寸锚点。"""
        from app.services.image_service import generate_image
        import tempfile
        from PIL import Image

        tmp_paths = []
        for _ in range(3):
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
                tmp_paths.append(f.name)
                Image.new("RGB", (64, 64), color="white").save(f.name)

        mock_build.return_value = "基础替换提示词（不含任何锚点数值）"
        mock_call.return_value = Path(tmp_paths[2])

        try:
            generate_image(ref_path=tmp_paths[0], product_path=tmp_paths[1], prompt="")
            call_prompt = mock_call.call_args[0][1]
            self.assertIn("尺寸锚点固定规则", call_prompt, "必须强制追加固定尺寸锚点章节")
            self.assertIn("1/3", call_prompt)
            self.assertIn("层高", call_prompt)
        finally:
            for p in tmp_paths:
                Path(p).unlink(missing_ok=True)


class TestReplacementPromptSystem(unittest.TestCase):
    """REPLACEMENT_PROMPT_SYSTEM 必须是专业 Agent 角色的动态生成指令，而非针对某类图片的写死话术。"""

    def test_has_professional_agent_role(self):
        """必须设定专业 Agent 角色（摄影师/布景师/设计师等）。"""
        from app.services.agent_service import REPLACEMENT_PROMPT_SYSTEM
        role_kw = ["摄影师", "布景师", "设计师", "灯光"]
        self.assertTrue(
            any(k in REPLACEMENT_PROMPT_SYSTEM for k in role_kw),
            f"必须包含专业角色设定，需包含以下之一: {role_kw}",
        )

    def test_requires_dynamic_generation(self):
        """必须要求基于当前两张图动态生成，禁止套用固定话术。"""
        from app.services.agent_service import REPLACEMENT_PROMPT_SYSTEM
        dynamic_kw = ["动态", "即时观察", "眼前", "禁止套用", "每张图"]
        self.assertTrue(
            any(k in REPLACEMENT_PROMPT_SYSTEM for k in dynamic_kw),
            f"必须包含动态生成要求，需包含以下之一: {dynamic_kw}",
        )

    def test_no_hardcoded_category_example(self):
        """不得写死当前测试图的具体品类（吊扇灯），应使用通用方法论表述。"""
        from app.services.agent_service import REPLACEMENT_PROMPT_SYSTEM
        self.assertNotIn("吊扇灯", REPLACEMENT_PROMPT_SYSTEM, "不得写死'吊扇灯'特定品类示例")
        self.assertNotIn("如果旧商品是吊扇灯", REPLACEMENT_PROMPT_SYSTEM)

    def test_keeps_key_sections(self):
        """核心章节结构必须保留（主体/附件区分、尺寸约束、负面约束）。"""
        from app.services.agent_service import REPLACEMENT_PROMPT_SYSTEM
        for section in ["主体", "附件", "尺寸约束", "负面约束"]:
            self.assertIn(section, REPLACEMENT_PROMPT_SYSTEM, f"必须保留「{section}」章节")
        # 核心方法论保留：附件不得作为尺寸基准
        self.assertIn("不得作为新商品尺寸", REPLACEMENT_PROMPT_SYSTEM)
        self.assertIn("完全移除", REPLACEMENT_PROMPT_SYSTEM)


if __name__ == "__main__":
    unittest.main()

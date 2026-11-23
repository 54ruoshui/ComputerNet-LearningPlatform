"""跨模块共享的领域常量（零依赖叶子模块，可被 services/web/scripts 安全导入）"""

# MCQ 子系统的合法层（含第 6 章网络安全）
VALID_LAYERS = {"物理层", "数据链路层", "网络层", "传输层", "应用层", "网络安全"}
VALID_DIFFICULTIES = {"basic", "medium", "hard"}

# 图谱 Layer 节点用「运输层」（教材叫法），MCQ 子系统用「传输层」，两侧同义兼容
LAYER_ALIASES = {"传输层": "运输层", "运输层": "传输层"}

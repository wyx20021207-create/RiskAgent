# -*- coding: utf-8 -*-
"""
AHP 输出数据模型
"""
from pydantic import BaseModel, Field, field_validator
from typing import List
import numpy as np


class AHPMatrixOutput(BaseModel):
    """AHP 打分矩阵输出"""
    factors: List[str] = Field(description="因子名称列表")
    matrix: List[List[float]] = Field(description="成对比较矩阵")

    @field_validator('matrix')
    @classmethod
    def validate_matrix(cls, v, info):
        # 获取 factors 字段 - Pydantic v2 语法
        factors = info.data.get('factors') if hasattr(info, 'data') else None
        if factors is None:
            return v
        n = len(factors)
        if len(v) != n:
            raise ValueError(f"矩阵行数 {len(v)} 与因子数 {n} 不匹配")
        for i, row in enumerate(v):
            if len(row) != n:
                raise ValueError(f"矩阵第 {i} 行长度 {len(row)} 与因子数 {n} 不匹配")
        return v

    def to_numpy(self) -> np.ndarray:
        """转换为 NumPy 数组"""
        return np.array(self.matrix)


class AHPScoringOutput(BaseModel):
    """完整的 AHP 打分输出"""
    analysis_summary: str = Field(description="分析摘要")
    exposure_ahp: AHPMatrixOutput = Field(description="孕灾环境 AHP 打分")
    vulnerability_ahp: AHPMatrixOutput = Field(description="脆弱性 AHP 打分")
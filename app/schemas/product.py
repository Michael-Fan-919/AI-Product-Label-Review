"""Schemas for product classification and extracted profile data."""

from typing import Literal

from pydantic import BaseModel, Field


class ProductProfile(BaseModel):
    product_name: str | None = Field(default=None, description="商品名称")
    category: Literal[
        "food", "beverage", "food_contact", "daily_goods", "toy", "disinfectant", "unknown"
    ] = Field(description="商品一级分类编码")
    subcategory: str | None = Field(default=None, description="商品二级分类")
    packaging_type: str | None = Field(default=None, description="包装或销售形态")
    usage: str | None = Field(default=None, description="商品用途")
    sales_channel: str | None = Field(default=None, description="销售渠道或对象")
    market: str | None = Field(default=None, description="目标市场")
    ingredients: list[str] = Field(default_factory=list, description="配料或材料")
    claims: list[str] = Field(default_factory=list, description="标签声称")
    source_indices: list[int] = Field(default_factory=list, description="支持分类的 OCR 行零起始索引")
    classification_basis: str = Field(description="根据商品文本作出分类的理由")
    candidate_categories: list[str] = Field(default_factory=list, description="存在歧义时的其他候选类别")
    needs_confirmation: bool = Field(description="是否需要人工确认")
    confirmation_reason: str | None = Field(default=None, description="需要确认的原因")


class ProductClassification(BaseModel):
    product_profile: ProductProfile

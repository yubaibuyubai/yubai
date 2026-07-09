"""
数据库连接与会话管理
- 创建 SQLAlchemy 引擎和会话工厂
- 提供 get_db 依赖注入函数，供 API 层使用
"""

from sqlalchemy import create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

from app.config.settings import settings


engine = create_engine(
    settings.DATABASE_URL,
    pool_size=10,
    max_overflow=20,
    pool_pre_ping=True,
    echo=settings.DEBUG,
)

SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine,
)

Base = declarative_base()


def get_db():
    """
    获取数据库会话的依赖注入函数
    在 FastAPI 路由中通过 Depends(get_db) 使用
    """
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
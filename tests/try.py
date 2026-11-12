# %%
from pydantic import BaseModel, ValidationError

class User(BaseModel):
    id: int
    name: str
    email: str | None = None

# 输入普通的字典数据
data = {"id": 1, "name": "Alice", "email": "alice@example.com"}

try:
    # 使用 model_validate 进行验证和转换
    user = User.model_validate(data)
    print(user)          # id=1 name='Alice' email='alice@example.com'
    print(isinstance(user, User))  # True
except ValidationError as e:
    print(e)

# %%

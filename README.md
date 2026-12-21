# LangGraph + DeepSeek 初始化项目

Python 3.12 项目骨架，使用 LangGraph 组织最小对话流程，并通过 LangChain DeepSeek 集成调用 DeepSeek API。OCR 依赖暂未加入。

## Windows 初始化

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

在 `.env` 中填写 `DEEPSEEK_API_KEY`。默认模型为 `deepseek-flash`，可通过 `DEEPSEEK_MODEL` 修改。

## 运行

```powershell
python -m app.main "你好，请简要介绍自己。"
```

## Git 备份

项目使用本地 Git 仓库。`.env`、`.venv` 和 Python 缓存均被忽略；提交前可运行：

```powershell
git status
git add .
git commit -m "描述本次修改"
```

配置远程仓库后，可用 `git push -u origin main` 保存远程备份。

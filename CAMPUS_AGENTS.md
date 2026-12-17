# CAMPUS_AGENTS.md — 高校定制版的仓库约束

本仓库是 **Octop 高校定制版（campus build）** 使用的 `octop-harness`。上游是腾讯官方的
`TencentCloud/octop-harness`，我们**不 fork**，而是自己建仓库、把上游当只读 remote，
**基于上游的发布 tag 做改动并打出自己的 tag**；上游发新版本时同步进来、打新 tag。

任何人（包括 AI Agent）在本仓库改动前，先读这份文件。

---

## 1. 远程与分支

| 远程 | 地址 | 用途 |
|------|------|------|
| `origin` | `git@github.com:itlemon/octop-harness.git` | 我们自己的仓库，**所有 push / tag 都推这里** |
| `upstream` | `git@github.com:TencentCloud/octop-harness.git` | 上游，**只读**，只做 `git fetch`，禁止 push |

| 分支 | 角色 |
|------|------|
| `main` | 上游镜像，**不写业务代码**。只允许 `git merge --ff-only upstream/main` 或从上游 tag 快进 |
| `campus/main` | 我们的定制主线，生产用 tag 都打在这里 |
| `sync/upstream-<版本>` | 同步上游专用分支，冲突只在这里解（见 §4） |
| `feature/*` / `fix/*` | 日常开发分支，从 `campus/main` 拉出 |

**禁止**：向 `upstream` push；在 `main` 上写定制代码；`git push --force` 任何已推送的分支或 tag；
移动/覆盖已发布的 `v*-campus.*` tag。

---

## 2. 版本号与 tag（核心约定）

| 对象 | 格式 | 例子 |
|------|------|------|
| `pyproject.toml` 的 `version` | 上游版本 + PEP 440 local 段 `+campus.N` | `1.0.14+campus.1` |
| git tag | `v` + 上游版本 + `-campus.N` | `v1.0.14-campus.1` |

规则：

1. **基线版本就是上游 tag 的版本**：基于 `v1.0.14` 改，版本号必须是 `1.0.14+campus.N`，
   **不能**保持 `1.0.14`——否则消费方写 `==1.0.14` 时上游包和我们的包都会匹配，装到哪个是未定义的。
2. **`N` 从 1 开始递增**：同一上游基线上每发布一次 campus 构建就 +1（`campus.1` → `campus.2`），
   即使只是修 campus 自己的 bug。
3. **tag 打在 `campus/main` 的提交上**，用附注 tag：
   ```bash
   git tag -a v1.0.14-campus.1 -m "campus build based on upstream v1.0.14"
   git push origin campus/main v1.0.14-campus.1
   ```
4. **已发布的 tag 不可变**。要改内容就发新的 `campus.N`；移动旧的 tag 会让消费方
   `uv.lock` 里锁定的 commit 与 tag 不一致。
5. 上游的 tag（`v1.0.14` 等）原样保留，指向 upstream 的分支；不要往上打自己的提交。

---

## 3. 首次基于某个上游基线建立定制线

```bash
git fetch upstream --prune --tags
git remote set-url --push upstream DISABLED          # 防止误推上游
git switch -c campus/main v1.0.14                    # 从上游 tag 起，不是从 upstream/main 起
```

在 `campus/main` 上做定制改动，至少包含：

- `pyproject.toml`：`version = "1.0.14+campus.1"`
- `src/octop_harness/campus_capabilities.py`：

  ```python
  CAPABILITIES: dict[str, bool] = {
      "per_turn_memory_namespace": True,   # 只有真的实现并测过才写 True
      "per_turn_write_root": True,
  }
  ```

  这个模块是消费方（campus-octop）的能力探针；**新增能力用新文件，不改上游文件**，
  这样以后同步上游不会冲突。

改动组织：

- 每个能力/主题一个 commit，提交信息写清“为什么”，便于以后定位与回溯。
- **不顺手改格式、不重排 import、不重命名上游符号**——只看行为的最小 diff，冲突越少越好。
- 需要碰上游文件时，改动处加注释 `# CAMPUS-CUSTOM: <原因>`，同步时用 grep 一搜就能定位。

验证：`make all` 必须绿（format + lint + typecheck + test）。

---

## 4. 同步上游新版本（上游发布新 tag 时）

假设上游发了 `v1.0.16`：

```bash
git fetch upstream --prune --tags
git switch -c sync/upstream-1.0.16 campus/main
git merge --no-ff v1.0.16            # 直接合上游 tag，不依赖 main 分支
#   - 冲突逐个解；campus 的改动保留，上游新能力吸收进来
#   - pyproject.toml 的 version 行：取上游（1.0.16），再改回 "1.0.16+campus.1"
#   - 上游删了/改了被 campus 用到的 API：停下讨论，不要静默回退能力
make all                              # 不绿不合
git switch campus/main
git merge --no-ff sync/upstream-1.0.16
git push origin campus/main
git tag -a v1.0.16-campus.1 -m "campus build based on upstream v1.0.16"
git push origin v1.0.16-campus.1
```

铁律：

- **冲突只在 `sync/upstream-<版本>` 分支上解**，`campus/main` 上不解决冲突。
- 同步分支不合红代码；`make all` 绿了才 `--no-ff` 合回。
- 合回后保留 `sync/upstream-<版本>` 分支（至少一个版本周期），方便对照回溯。
- 如果上游删掉了 campus 依赖的东西，或某个能力需要重写：**停下来问负责人**，不要自行放弃能力或把
  `CAPABILITIES` 里的 `True` 悄悄改成 `False`。
- 不急于跟新版本时就不合；决定跟的时候再走上面流程，基线换成新 tag，`N` 重新从 1 开始。

---

## 5. 与消费方（campus-octop）的契约

campus-octop 通过 `pyproject.toml` 的 git tag 消费本仓库：

```toml
"octop-harness[...]==1.0.14+campus.1"

[tool.uv.sources]
octop-harness = { git = "https://github.com/itlemon/octop-harness.git", tag = "v1.0.14-campus.1" }
```

因此：

- **发布 tag 之前先确认打包可安装**（`uv build` / `make build` 通过），tag 是交付单位。
- 能力探针约定：`src/octop_harness/campus_capabilities.py` 里的 `CAPABILITIES: dict[str, bool]`。
  campus-octop 读取它判断当前安装的 harness 是否支持按用户隔离；**声明为 `True` 的能力必须真实可用且有测试**。
- 改版本号、tag 命名或能力名时，同步通知 campus-octop 一侧更新 `pyproject.toml` 与探针。
- 仓库需保持消费方可访问（当前为私有仓库，消费方 CI/镜像构建需有凭证）。

---

## 6. 不要做

- 不 fork 上游、不向 `upstream` push、不把上游仓库整体覆盖到 `campus/main`。
- 不 rebase 已推送的 `campus/main` 或已发布 tag 指向的提交。
- 不在 `main` 上写定制代码。
- 不把上游版本号直接留在 `pyproject.toml` 里（必须带 `+campus.N`）。
- 不在 `CAPABILITIES` 里写未实现的能力。

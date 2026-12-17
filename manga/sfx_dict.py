"""
日本漫画高频拟声词 / 拟态词（オノマトペ / SFX）专业词典。

日本漫画中大量情绪、动作与环境氛围依靠片假名/平假名拟声词传递，
普通翻译极易把 `ドキドキ` 直译或漏译，或把 `シーン` 误译为“场景（scene）”。
本词典作为只读工具（`sfx_lookup`）暴露给翻译 Agent，随时精准检索！
"""

from __future__ import annotations

import re

# 格式：日文假名 -> {"zh": 推荐中文漫画译法, "meaning": 场景释义, "style": 适用氛围}
MANGA_SFX_DICT: dict[str, dict[str, str]] = {
    # === 心跳 / 情绪 / 心理 ===
    "ドキドキ": {"zh": "扑通扑通", "meaning": "心跳加速、紧张或心动", "style": "情绪/心动"},
    "ドキッ": {"zh": "咯噔！", "meaning": "突然心惊、吓一跳或瞬间心动", "style": "瞬间震惊"},
    "ドクン": {"zh": "扑通", "meaning": "沉重的一声心跳", "style": "紧张/宿命感"},
    "ワクワク": {"zh": "雀跃", "meaning": "兴奋期待", "style": "轻快"},
    "ゾクッ": {"zh": "嗖——", "meaning": "脊背发凉、寒意袭来", "style": "恐怖/压迫"},
    "ゾクゾク": {"zh": "毛骨悚然", "meaning": "持续发寒或兴奋战栗", "style": "惊悚"},
    "イライラ": {"zh": "烦躁", "meaning": "焦躁不耐烦", "style": "怒气"},
    "ムカッ": {"zh": "火大！", "meaning": "瞬间生气、额头冒青筋", "style": "怒气"},
    "ビクッ": {"zh": "一颤！", "meaning": "受惊浑身一抖", "style": "惊吓"},
    "ギクッ": {"zh": "心虚！", "meaning": "被戳中痛处浑身僵住", "style": "尴尬/心虚"},
    "ガーン": {"zh": "晴天霹雳", "meaning": "遭受巨大打击石化", "style": "喜剧打击"},
    "ショック": {"zh": "打击！", "meaning": "受到冲击", "style": "震惊"},
    "シーン": {"zh": "鸦雀无声", "meaning": "极度安静、冷场（绝非英文 scene！）", "style": "冷场/寂静"},
    "シーーーン": {"zh": "一片死寂", "meaning": "漫长冷场", "style": "冷场"},
    "ニヤッ": {"zh": "奸笑", "meaning": "意味深长地嘴角上扬", "style": "反派/腹黑"},
    "ニヤニヤ": {"zh": "嘿嘿偷笑", "meaning": "憋不住的得意笑", "style": "调侃"},
    "ニコッ": {"zh": "微笑", "meaning": "灿烂一笑", "style": "治愈"},
    "クスッ": {"zh": "噗嗤", "meaning": "轻笑出声", "style": "轻快"},
    "ハッ": {"zh": "啊！", "meaning": "猛然回神/倒吸凉气", "style": "顿悟"},
    "ホッ": {"zh": "呼——", "meaning": "松了一口气", "style": "安心"},
    "ため息": {"zh": "叹气", "meaning": "无奈叹息", "style": "低落"},
    "ブルブル": {"zh": "瑟瑟发抖", "meaning": "因寒冷或恐惧发抖", "style": "恐惧"},
    "フラフラ": {"zh": "摇摇晃晃", "meaning": "头晕目眩站不稳", "style": "虚弱"},
    "クラッ": {"zh": "一阵眩晕", "meaning": "突然眼前发黑", "style": "晕眩"},
    "ジッ": {"zh": "盯——", "meaning": "一动不动地凝视", "style": "注视"},
    "ジロッ": {"zh": "斜睨", "meaning": "犀利地瞥一眼", "style": "警惕"},
    "キラッ": {"zh": "闪亮！", "meaning": "眼神/金属闪光", "style": "帅气/特效"},
    "キラキラ": {"zh": "闪闪发光", "meaning": "星星眼或光芒闪烁", "style": "华丽"},
    "ポッ": {"zh": "脸红", "meaning": "双颊泛红害羞", "style": "恋爱"},
    "ボッ": {"zh": "轰！", "meaning": "火焰突然燃起/瞬间爆红", "style": "火焰/害羞"},
    "ムスッ": {"zh": "鼓嘴", "meaning": "赌气不高兴", "style": "傲娇"},

    # === 战斗 / 冲击 / 压迫感 ===
    "ゴゴゴゴ": {"zh": "轰隆隆隆", "meaning": "强烈压迫感、大佬登场或地动山摇（JOJO经典）", "style": "威压"},
    "ドドドド": {"zh": "咚咚咚咚", "meaning": "猛烈震动、奔腾或热血气场", "style": "热血威压"},
    "ドン": {"zh": "咚！", "meaning": "重击、拍桌、震撼定格大画面", "style": "震撼"},
    "ドーン": {"zh": "轰咚！！", "meaning": "巨大冲击/大跨页亮相", "style": "震撼"},
    "バキッ": {"zh": "咔嚓！", "meaning": "硬物断裂或重拳击中", "style": "打击"},
    "ボコッ": {"zh": "砰！", "meaning": "闷响拳击", "style": "打击"},
    "バシッ": {"zh": "啪！", "meaning": "扇巴掌或拍打声", "style": "清脆打击"},
    "ビシッ": {"zh": "啪！", "meaning": "鞭打或帅气一指", "style": "利落"},
    "ズバッ": {"zh": "唰！", "meaning": "刀剑利落斩断", "style": "剑术"},
    "ザンッ": {"zh": "斩！", "meaning": "刀光凌厉挥斩", "style": "剑术"},
    "キンッ": {"zh": "铛！", "meaning": "刀剑金属碰撞", "style": "兵器"},
    "ガキン": {"zh": "锵！", "meaning": "重型武器格挡撞击", "style": "兵器"},
    "シュッ": {"zh": "嗖！", "meaning": "敏捷闪避或快速挥动", "style": "速度"},
    "ビュン": {"zh": "呼啸！", "meaning": "高速掠过破风声", "style": "高速"},
    "ダッ": {"zh": "蹬！", "meaning": "猛然起跑冲刺", "style": "动作"},
    "バッ": {"zh": "刷！", "meaning": "突然起身、展开或回头", "style": "敏捷动作"},
    "サッ": {"zh": "唰", "meaning": "迅速轻盈移动/拔刀", "style": "敏捷"},
    "ドカッ": {"zh": "哐！", "meaning": "猛踢或重物砸落", "style": "重击"},
    "ドサッ": {"zh": "扑通", "meaning": "人或重物倒地", "style": "倒地"},
    "バタン": {"zh": "砰！", "meaning": "用力关门或倒下", "style": "门/倒下"},
    "ガシャン": {"zh": "哗啦！", "meaning": "玻璃或瓷器碎裂", "style": "破碎"},
    "パリン": {"zh": "啪嚓", "meaning": "薄玻璃清脆碎裂", "style": "破碎"},
    "ズドン": {"zh": "轰隆！", "meaning": "炮击、枪声或巨物落地", "style": "爆炸"},
    "ドカーン": {"zh": "轰隆！！", "meaning": "大爆炸", "style": "爆炸"},
    "バリバリ": {"zh": "噼啪作响", "meaning": "电流滋滋作响或撕裂声", "style": "雷电"},
    "ビビッ": {"zh": "滋啦！", "meaning": "电流刺激或灵感一闪", "style": "雷电/直觉"},
    "ゴォォォ": {"zh": "呼轰轰——", "meaning": "烈火/狂风/能量咆哮", "style": "气势"},
    "ブワァッ": {"zh": "呼啦——", "meaning": "烟雾、披风或气浪猛然炸开", "style": "气浪"},

    # === 日常动作 / 脚步 / 开门 ===
    "スタスタ": {"zh": "噔噔噔", "meaning": "快步轻快行走", "style": "脚步"},
    "コツコツ": {"zh": "哒哒哒", "meaning": "皮鞋/高跟鞋清脆脚步声", "style": "脚步"},
    "ドタドタ": {"zh": "咚咚咚", "meaning": "慌忙沉重的奔跑声", "style": "奔跑"},
    "タタタッ": {"zh": "哒哒哒", "meaning": "轻快小跑", "style": "奔跑"},
    "トコトコ": {"zh": "踢踏踢踏", "meaning": "小步快走", "style": "可爱脚步"},
    "ガチャ": {"zh": "咔嚓", "meaning": "拧开门把手", "style": "开门"},
    "ガラガラ": {"zh": "哗啦啦", "meaning": "拉开日式推拉门（教室门/拉门）", "style": "推拉门"},
    "コンコン": {"zh": "咚咚", "meaning": "敲门声", "style": "敲门"},
    "キィー": {"zh": "吱呀——", "meaning": "老旧门轴摩擦声", "style": "旧门/恐怖"},
    "ギュッ": {"zh": "紧握", "meaning": "紧紧抱住或攥紧拳头", "style": "用力"},
    "ポン": {"zh": "啪", "meaning": "轻拍肩膀或敲手心", "style": "轻拍"},
    "ペコッ": {"zh": "鞠躬", "meaning": "礼貌低头致意", "style": "礼节"},
    "コクッ": {"zh": "点头", "meaning": "轻轻点头", "style": "动作"},
    "プルプル": {"zh": "颤抖", "meaning": "轻微发抖或果冻晃动", "style": "颤动"},
    "パチパチ": {"zh": "啪啪啪", "meaning": "鼓掌或眨眼/火星爆裂", "style": "掌声/火星"},
    "パラパラ": {"zh": "哗啦", "meaning": "翻书声或零星小雨", "style": "翻页/雨"},
    "カリカリ": {"zh": "沙沙", "meaning": "铅笔快速书写声", "style": "书写"},
    "ピコン": {"zh": "叮咚", "meaning": "手机消息提示或灵感乍现", "style": "提示音"},
    "プルルル": {"zh": "嘟噜噜——", "meaning": "电话响铃", "style": "电话"},
    "ブーブー": {"zh": "嗡嗡", "meaning": "手机震动或抱怨嘟囔", "style": "震动"},

    # === 吃喝 / 生理 ===
    "ゴクッ": {"zh": "咕咚", "meaning": "紧张吞口水或喝水", "style": "吞咽"},
    "ゴクゴク": {"zh": "咕嘟咕嘟", "meaning": "大口喝水", "style": "饮水"},
    "モグモグ": {"zh": "吧唧吧唧", "meaning": "细嚼慢咽吃东西", "style": "进食"},
    "パクッ": {"zh": "啊呜", "meaning": "张口咬下", "style": "进食"},
    "グゥゥ": {"zh": "咕噜噜", "meaning": "肚子饿得叫", "style": "肚子叫"},
    "スースー": {"zh": "呼——呼——", "meaning": "安稳熟睡呼吸声", "style": "睡眠"},
    "グッスリ": {"zh": "呼呼大睡", "meaning": "沉睡", "style": "睡眠"},
    "ハァハァ": {"zh": "哈啊哈啊", "meaning": "剧烈运动后大口喘气", "style": "喘息"},
    "ゼェゼェ": {"zh": "呼哧呼哧", "meaning": "精疲力竭地喘息", "style": "疲惫"},
    "ポロポロ": {"zh": "扑簌簌", "meaning": "眼泪止不住滚落", "style": "哭泣"},
    "シクシク": {"zh": "抽泣", "meaning": "小声啜泣", "style": "哭泣"},
    "ワァァン": {"zh": "哇啊啊——", "meaning": "放声大哭", "style": "大哭"},

    # === 自然环境 ===
    "ザァァァ": {"zh": "哗啦啦——", "meaning": "倾盆大雨", "style": "雨声"},
    "ポツポツ": {"zh": "滴答滴答", "meaning": "开始飘落雨滴", "style": "小雨"},
    "ヒュー": {"zh": "呼——", "meaning": "寒风吹过", "style": "风声"},
    "ザワザワ": {"zh": "窃窃私语", "meaning": "人群骚动议论或树叶沙沙响", "style": "人群/风"},
    "ガヤガヤ": {"zh": "熙熙攘攘", "meaning": "热闹喧哗的人群声", "style": "喧闹"},
    "チリンチリン": {"zh": "叮铃铃", "meaning": "风铃或自行车铃声", "style": "铃声"},
    "キーンコーンカーンコーン": {"zh": "叮咚叮咚——", "meaning": "日本学校上下课钟声", "style": "校园钟声"},
    "ミーンミーン": {"zh": "知了——知了——", "meaning": "夏日蝉鸣", "style": "夏天"},
    "カーカー": {"zh": "嘎——嘎——", "meaning": "乌鸦叫声（常用于冷场或黄昏）", "style": "乌鸦/冷场"},
}


def _hiragana_to_katakana(text: str) -> str:
    out = []
    for ch in text:
        code = ord(ch)
        if 0x3041 <= code <= 0x3096:
            out.append(chr(code + 0x60))
        else:
            out.append(ch)
    return "".join(out)


def _normalize_sfx(text: str) -> str:
    cleaned = re.sub(r"[\s！!？?・…—\-~～]+", "", text.strip())
    return _hiragana_to_katakana(cleaned)


def lookup_sfx(kana: str) -> dict[str, str] | None:
    """精确与模糊查询日本漫画拟声词（自动兼容平假名/片假名及重复拉长音）。"""
    norm = _normalize_sfx(kana)
    if not norm:
        return None
    if norm in MANGA_SFX_DICT:
        return {"kana": norm, **MANGA_SFX_DICT[norm]}

    # 尝试去重尾音（例如 ドンッ / ゴゴゴゴゴ -> ゴゴゴゴ）
    compact = re.sub(r"ー{2,}", "ー", norm)
    if compact in MANGA_SFX_DICT:
        return {"kana": compact, **MANGA_SFX_DICT[compact]}

    # 子串匹配优先取最长命中
    candidates = [
        (k, v) for k, v in MANGA_SFX_DICT.items() if k in norm or norm in k
    ]
    if candidates:
        best_k, best_v = max(candidates, key=lambda kv: len(kv[0]))
        return {"kana": best_k, **best_v}
    return None


def search_sfx(keyword: str, limit: int = 8) -> list[dict[str, str]]:
    """按假名、中文或场景关键字检索拟声词（供 Agent 工具分页查询）。"""
    q = keyword.strip()
    if not q:
        return [{"kana": k, **v} for k, v in list(MANGA_SFX_DICT.items())[:limit]]
    norm_q = _normalize_sfx(q)
    hits: list[dict[str, str]] = []
    for k, v in MANGA_SFX_DICT.items():
        if norm_q in k or q in v["zh"] or q in v["meaning"] or q in v["style"]:
            hits.append({"kana": k, **v})
            if len(hits) >= limit:
                break
    return hits

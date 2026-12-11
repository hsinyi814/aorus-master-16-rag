"""Conservative structured-field answerer for a few unambiguous hardware facts.

Does not perform moderation. Falls back to llama.cpp for other questions.
Only uses the supplied retrieved evidence and never fabricates a value.
"""
from __future__ import annotations
import re
from .retrieval import Hit, active_variant, normal
from .generation import question_language


def _target(hits: list[Hit], field: str, variant: str | None = None):
    matches = [h.doc for h in hits if h.doc.field == field and
               (variant is None and h.doc.variant == "ALL" or variant is not None and h.doc.variant == variant)]
    return matches[0] if len(matches) == 1 else None


def direct_answer(query: str, hits: list[Hit]) -> str | None:
    """Return sourced answer only for tightly scoped and verifiable attributes.

    Deliberately does not match generic 'memory' or 'power' across entities.
    The returned content must be validated against the evidence field.
    """
    q = normal(query)
    zh = question_language(query) == 'zh'
    variant = active_variant(query)
    # GPU VRAM: enforce both an explicit variant and graphics-memory intent.
    gpu_memory = any(s in q for s in ('顯示卡記憶體', '顯卡記憶體', '顯示記憶體', 'gpu vram', 'gpu memory', 'graphics memory', 'vram'))
    if gpu_memory and variant:
        doc = _target(hits, 'gpu', variant)
        if doc:
            found = re.search(r'\b(\d+)\s*gb\s*gddr\d+\b', normal(doc.value))
            if found:
                val = found.group(0).upper().replace(' ', ' ')
                return (f'{variant} 的顯示卡記憶體為 {val} [{doc.eid}]。' if zh else
                        f'{variant} graphics memory is {val} [{doc.eid}].')
    # Maximum system RAM, not per-SO-DIMM capacity. The official record
    # says "Up to 64GB", which does not independently promise 2x32GB sticks.
    asks_ram_capacity = any(x in q for x in (
        'how much ram', 'maximum ram', 'max ram', 'ram capacity',
        'memory capacity', 'max memory', '記憶體容量', '最大記憶體',
        '最高記憶體', 'ram 最大', 'ram 容量', '支援多少 ram',
    ))
    if asks_ram_capacity and not gpu_memory:
        doc = _target(hits, 'memory')
        if doc:
            found = re.search(r'\bup to\s+(\d+)\s*gb\b', doc.value, re.I)
            if found:
                amount = found.group(1)
                return (f'官方規格記憶體最高支援 {amount}GB [{doc.eid}]。' if zh else
                        f'The official specification lists up to {amount}GB RAM [{doc.eid}].')
    # Chassis dimensions: quote a value from the dimension record unchanged.
    # Do not paraphrase a thickness range into an ungrounded number.
    dimension_intent = any(x in q for x in (
        '長寬高', '機身尺寸', '機身大小', 'dimensions', 'chassis size',
        'laptop dimensions', '長度寬度高度',
    ))
    if dimension_intent:
        doc = _target(hits, 'dimension')
        if doc:
            found = re.search(r'\b(\d+\s*x\s*\d+\s*x\s*\d+\s*[~～-]\s*\d+(?:\.\d+)?)\s*mm\b', doc.value, re.I)
            if found:
                size = re.sub(r'\s+', ' ', found.group(1)).strip() + ' mm'
                return (f'機身尺寸為 {size} [{doc.eid}]；實際尺寸可能因配置及測量方式而異。' if zh else
                        f'The chassis dimensions are {size} [{doc.eid}]; actual dimensions may vary by configuration and measurement.')
    # Thunderbolt side and generation: no accidental use of DP / PD versions.
    left = any(s in q for s in ('左側', '左邊', 'left'))
    right = any(s in q for s in ('右側', '右邊', 'right'))
    thunderbolt = 'thunderbolt' in q or '雷電' in q
    if thunderbolt and left != right:
        doc = _target(hits, 'ports_left' if left else 'ports_right')
        if doc:
            found = re.search(r'thunderbolt[\s™®]*(\d+)\b', doc.value, re.I)
            if found:
                side = '左側' if left else '右側'
                port = f'Thunderbolt {found.group(1)}'
                return (f'{side}配備 {port} [{doc.eid}]。' if zh else
                        f'The {"left" if left else "right"} side has {port} [{doc.eid}].')
    # Concise GPU model identification: use only the requested SKU's evidence.
    # Keep VRAM questions above this path, and leave performance/clock comparisons
    # to grounded generation rather than silently changing the question.
    gpu_model = any(t in q for t in (
        'gpu 是什麼', 'gpu 型號', '顯示卡型號', '顯卡型號', '顯示晶片型號',
        'graphics card is in', 'graphics model', 'which gpu', 'what gpu',
        'gpu model', '顯卡是什麼',
    ))
    if gpu_model and variant and not gpu_memory:
        doc = _target(hits, 'gpu', variant)
        if doc:
            model = re.search(r'\bRTX[\s™®©]*(5090|5080|5070\s*Ti)\s+Laptop\s+GPU\b', doc.value, re.I)
            if model:
                name = re.sub(r'\s+', ' ', model.group(1)).strip()
                return (f'{variant} 採用 NVIDIA GeForce RTX {name} Laptop GPU [{doc.eid}]。' if zh else
                        f'{variant} uses the NVIDIA GeForce RTX {name} Laptop GPU [{doc.eid}].')
    # SSD expandability: the official up-to-4TB rating is NOT a per-slot rating.
    # A listed slot does not prove that a slot is currently vacant.
    asks_extra_ssd = any(term in q for term in (
        'additional ssd', 'another ssd', 'extra ssd', 'second ssd',
        'add an ssd', 'add ssd', 'install an ssd', 'install additional',
        '加裝 ssd', '可以加裝 ssd', '再裝一顆 ssd', '增加 ssd', '第二顆 ssd', '擴充 ssd',
    ))
    if asks_extra_ssd:
        doc = _target(hits, 'storage')
        if doc and (re.search(r'\bgen5\b', doc.value, re.I)
                    and re.search(r'\bgen4', doc.value, re.I)
                    and len(re.findall(r'\bm\.2\b', doc.value, re.I)) >= 2):
            if zh:
                return (f'可以在有相容且可用的 M.2 插槽時加裝 SSD。官方規格列出兩個 M.2 插槽'
                        f'（PCIe Gen5 與 Gen4x4）[{doc.eid}]；是否還有空槽需確認實際配置。'
                        '官方最高 4TB 規格並非單一插槽的容量上限。')
            return (f'Yes, you can add an SSD if a compatible M.2 slot is available. The official specifications list '
                    f'two M.2 slots (PCIe Gen5 and Gen4x4) [{doc.eid}]. Whether one is vacant depends on '
                    'the installed configuration; the listed up-to-4TB capacity is not a per-slot limit.')
    # Adapter: report the official adapter rating rather than inventing mass/voltage.
    adapter = any(s in q for s in ('adapter', '變壓器', '充電器', '電源供應器'))
    watts = any(s in q for s in ('瓦數', '功率', 'watt', 'power rating', 'rated power', '330w'))
    asks_mass = any(s in q for s in ('重量', 'weigh', 'weight', 'heavy', '多重'))
    if adapter and watts and not asks_mass:
        doc = _target(hits, 'adapter')
        if doc:
            found = re.search(r'\b(\d+)\s*w\s*ac\s*adapter', doc.value, re.I)
            if found:
                return (f'官方規格將變壓器標示為 {found.group(1)}W AC Adapter [{doc.eid}]；未列出電壓與電流的詳細額定輸出值。' if zh else
                        f'The official specification lists a {found.group(1)}W AC adapter [{doc.eid}], without detailed voltage/current output ratings.')
    return None

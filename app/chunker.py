import os
import re
import glob
import hashlib
from collections import defaultdict
from typing import List, Dict, Any, Tuple, Optional

from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from lxml import etree


XS_NS = "http://www.w3.org/2001/XMLSchema"
TOP_KINDS = {"simpleType", "complexType", "element", "group", "attributeGroup"}
SUB_CHUNK_THRESHOLD = 6000
SOFT_CAP_CHARS = 8000  # target maximum chunk text length, fits in jina-v3's 8k token ctx
ENUM_SNIPPET_CAP = 1500  # truncate raw XSD snippet for enum-heavy simpleTypes

# {folder_signature: {"defs": ..., "uses_by": ..., "elements": ...}}
_xsd_index_cache: Dict[str, Dict[str, Any]] = {}


def _file_hash(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()[:16]


def _load_documents(file_path: str):
    """Load documents using the appropriate LangChain loader based on file extension."""
    ext = file_path.lower().rsplit(".", 1)[-1]
    if ext == "pdf":
        try:
            loader = PyPDFLoader(file_path)
            return loader.load()
        except Exception as exc:
            msg = str(exc)
            # pypdf raises this when cryptography is missing (should not happen now)
            if "cryptography" in msg.lower():
                raise RuntimeError(
                    f"Failed to read PDF — the cryptography package is required: {msg}"
                ) from exc
            # PDF is protected by a user password
            if "password" in msg.lower() or "encrypted" in msg.lower():
                raise RuntimeError(
                    "This PDF is password-protected. "
                    "Please remove the password before uploading."
                ) from exc
            raise
    elif ext == "docx":
        loader = Docx2txtLoader(file_path)
    else:
        loader = TextLoader(file_path, encoding="utf-8")
    return loader.load()


def paragraph_chunks_with_meta(
    file_path: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> Tuple[List[str], List[Dict[str, Any]]]:
    """
    Returns (chunks, meta_list) where meta_list[i] corresponds to chunks[i].
    Branches on file extension: .xsd uses structure-aware chunking,
    everything else uses LangChain RecursiveCharacterTextSplitter.
    """
    ext = file_path.lower().rsplit(".", 1)[-1]
    if ext == "xsd":
        return xsd_chunks_with_meta(file_path)

    docs = _load_documents(file_path)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    split_docs = splitter.split_documents(docs)

    file_stat = os.stat(file_path)
    file_type = ext
    fhash = _file_hash(file_path)
    file_size = file_stat.st_size
    total = len(split_docs)

    chunks: List[str] = []
    meta_list: List[Dict[str, Any]] = []

    for i, doc in enumerate(split_docs):
        text = doc.page_content.strip()
        if not text:
            continue

        if i == 0:
            position = "first"
        elif i == total - 1:
            position = "last"
        else:
            position = "middle"

        meta_list.append({
            "source":          os.path.basename(file_path),
            "file_type":       file_type,
            "file_size_bytes": file_size,
            "file_hash":       fhash,
            "page_number":     doc.metadata.get("page"),
            "section_heading": doc.metadata.get("source", ""),
            "chunk_index":     i,
            "total_chunks":    total,
            "chunk_position":  position,
            "word_count":      len(text.split()),
            "char_len":        len(text),
        })
        chunks.append(text)

    actual_total = len(chunks)
    for m in meta_list:
        m["total_chunks"] = actual_total

    return chunks, meta_list


# ══════════════════════════════════════════════════════════════════════════════
#  XSD-aware chunking
# ══════════════════════════════════════════════════════════════════════════════

def _local(tag: Any) -> Optional[str]:
    if not isinstance(tag, str):
        return None
    return etree.QName(tag).localname


def _parse_xsd(path: str) -> etree._ElementTree:
    parser = etree.XMLParser(remove_blank_text=True, remove_comments=True)
    return etree.parse(path, parser)


def _xs(local: str) -> str:
    return f"{{{XS_NS}}}{local}"


def _direct_doc(elem) -> str:
    """Concat <annotation>/<documentation> that are direct children of elem."""
    out: List[str] = []
    for ann in elem.findall(_xs("annotation")):
        for d in ann.findall(_xs("documentation")):
            text = "".join(d.itertext()).strip()
            if text:
                out.append(text)
    return "\n".join(out)


def _enumerations(elem) -> List[Dict[str, str]]:
    """Pull <enumeration value="..."> + their docs from a simpleType subtree."""
    out: List[Dict[str, str]] = []
    for enum in elem.iter(_xs("enumeration")):
        value = enum.get("value", "")
        doc = ""
        ann = enum.find(_xs("annotation"))
        if ann is not None:
            d = ann.find(_xs("documentation"))
            if d is not None:
                doc = "".join(d.itertext()).strip()
        out.append({"value": value, "doc": doc})
    return out


def _collect_refs(elem) -> List[str]:
    """All type/base/ref attribute values referenced anywhere in elem's subtree.
    Strips namespace prefixes; XSD builtins like 'xsd:string' are filtered later
    against the global defs map, so only user-defined type names survive."""
    refs: List[str] = []
    for el in elem.iter():
        if not isinstance(el.tag, str):
            continue
        for attr in ("type", "base", "ref"):
            v = el.get(attr)
            if not v:
                continue
            local = v.split(":", 1)[-1]
            if local:
                refs.append(local)
    return refs


def _get_base(elem) -> Optional[str]:
    """Find immediate base type: <restriction base="..."> or <extension base="...">."""
    for tag in ("restriction", "extension"):
        for r in elem.iter(_xs(tag)):
            base = r.get("base")
            if base:
                return base.split(":", 1)[-1]
            return None
    return None


def _serialize(elem) -> str:
    return etree.tostring(elem, pretty_print=True, encoding="unicode")


def _folder_signature(folder: str) -> str:
    """Cache key that invalidates when any .xsd in the folder changes."""
    parts = [folder]
    for path in sorted(glob.glob(os.path.join(folder, "*.xsd"))):
        try:
            st = os.stat(path)
            parts.append(f"{os.path.basename(path)}:{st.st_size}:{int(st.st_mtime)}")
        except OSError:
            continue
    return "|".join(parts)


def _xsd_global_index(folder: str) -> Dict[str, Any]:
    """Build a folder-wide index across every .xsd:
       defs:     {type_name: defining_filename}
       uses_by:  {type_name: [referrer_type_names...]}     (reverse refs)
       elements: {type_name: lxml element}                 (for glossary tree walk)
    """
    folder = os.path.abspath(folder)
    sig = _folder_signature(folder)
    cached = _xsd_index_cache.get(sig)
    if cached is not None:
        return cached

    defs: Dict[str, str] = {}
    uses_by: Dict[str, set] = defaultdict(set)
    elements: Dict[str, Any] = {}

    # Sort so canonical modular files (datatypes.xsd, ecl.xsd, structures.xsd, …)
    # are processed before flattened aggregates. We never overwrite an existing
    # def, so the first-seen file becomes the canonical owner. Push files whose
    # name contains "flatten" to the end.
    files = sorted(
        glob.glob(os.path.join(folder, "*.xsd")),
        key=lambda p: (1 if "flatten" in os.path.basename(p).lower() else 0,
                       os.path.basename(p).lower()),
    )
    for path in files:
        try:
            tree = _parse_xsd(path)
        except Exception:
            continue
        root = tree.getroot()
        fname = os.path.basename(path)
        for child in root:
            kind = _local(child.tag)
            if kind not in TOP_KINDS:
                continue
            name = child.get("name")
            if not name:
                continue
            if name not in defs:
                defs[name] = fname
                elements[name] = child
            for r in _collect_refs(child):
                if r and r != name:
                    uses_by[r].add(name)

    index = {
        "defs": defs,
        "uses_by": {k: sorted(v) for k, v in uses_by.items()},
        "elements": elements,
    }
    _xsd_index_cache[sig] = index
    return index


def _build_chunk_text(
    kind: str,
    name: str,
    source_file: str,
    base: Optional[str],
    uses: List[str],
    used_by: List[str],
    doc: str,
    enums: List[Dict[str, str]],
    snippet: str,
    part_label: Optional[str] = None,
) -> str:
    header = f"{kind} {name} ({source_file})"
    if part_label:
        header += f" [{part_label}]"

    summary_bits: List[str] = []
    if base:
        summary_bits.append(f"extends {base}")
    if uses:
        head = ", ".join(uses[:20])
        if len(uses) > 20:
            head += f", … (+{len(uses) - 20} more)"
        summary_bits.append(f"uses: {head}")
    if used_by:
        head = ", ".join(used_by[:20])
        if len(used_by) > 20:
            head += f", … (+{len(used_by) - 20} more)"
        summary_bits.append(f"used by: {head}")
    summary = " | ".join(summary_bits)

    sections: List[str] = [header]
    if summary:
        sections.append(summary)
    if doc:
        sections.append(doc)
    if enums:
        lines = ["Allowed values:"]
        for e in enums:
            if e["doc"]:
                lines.append(f"  - {e['value']}: {e['doc']}")
            else:
                lines.append(f"  - {e['value']}")
        sections.append("\n".join(lines))
    sections.append(snippet.strip())
    return "\n\n".join(sections)


def _find_body(elem) -> Optional[Any]:
    """Descend into complexType to find the sequence/choice/all that holds children,
    skipping through complexContent/simpleContent + restriction/extension wrappers."""
    for child in elem:
        if not isinstance(child.tag, str):
            continue
        local = _local(child.tag)
        if local in ("sequence", "choice", "all"):
            return child
        if local in ("complexContent", "simpleContent"):
            for inner in child:
                if not isinstance(inner.tag, str):
                    continue
                il = _local(inner.tag)
                if il in ("restriction", "extension"):
                    for inner2 in inner:
                        if not isinstance(inner2.tag, str):
                            continue
                        il2 = _local(inner2.tag)
                        if il2 in ("sequence", "choice", "all"):
                            return inner2
    return None


def _slim_enum_snippet(name: str, base: Optional[str], note: str = "") -> str:
    """A compact XSD shell for enum-heavy simpleTypes — the actual values are
    rendered in the chunk's 'Allowed values' section so the raw XML is redundant."""
    base_attr = f' base="{base}"' if base else ""
    body = f"    <!-- {note} -->\n" if note else ""
    return (
        f'<xsd:simpleType name="{name}">\n'
        f'  <xsd:restriction{base_attr}>\n'
        f'{body}'
        f'  </xsd:restriction>\n'
        f'</xsd:simpleType>'
    )


def _split_simple_type_enums(
    name: str,
    enums: List[Dict[str, str]],
    base: Optional[str],
    soft_cap: int = SOFT_CAP_CHARS,
) -> List[Tuple[str, List[Dict[str, str]], str]]:
    """Batch a giant enumeration list across multiple chunks.
    Returns [(part_label, enum_subset, snippet_override), ...].
    Empty list signals 'no split needed; caller uses whole'."""
    overhead = 1200  # header + summary + doc + slim snippet + 'Allowed values:'
    avg_line = max(
        24,
        sum(len(e.get("value", "")) + len(e.get("doc", "")) + 6 for e in enums) // max(1, len(enums)),
    )
    per_batch = max(5, (soft_cap - overhead) // (avg_line + 4))
    groups: List[List[Dict[str, str]]] = []
    for i in range(0, len(enums), per_batch):
        groups.append(enums[i:i + per_batch])
    if len(groups) == 1:
        return []

    out: List[Tuple[str, List[Dict[str, str]], str]] = []
    for i, batch in enumerate(groups):
        label = f"part {i + 1} of {len(groups)}"
        first = batch[0].get("value", "")
        last = batch[-1].get("value", "")
        note = (
            f"enum batch {i + 1}/{len(groups)} ({first} … {last}); "
            f"contains {len(batch)} of {len(enums)} values"
        )
        out.append((label, batch, _slim_enum_snippet(name, base, note)))
    return out


def _split_complex_type(elem) -> List[Tuple[str, str]]:
    """If a complexType is too big, split into batches of its body's direct children,
    keeping each part under SUB_CHUNK_THRESHOLD chars. Returns [(label, snippet), ...]."""
    body = _find_body(elem)
    if body is None:
        return [("whole", _serialize(elem))]

    direct_children = [c for c in body if isinstance(c.tag, str)]
    if not direct_children:
        return [("whole", _serialize(elem))]

    groups: List[List[Any]] = [[]]
    cur = 0
    for c in direct_children:
        s = _serialize(c)
        if cur + len(s) > SUB_CHUNK_THRESHOLD and groups[-1]:
            groups.append([])
            cur = 0
        groups[-1].append(c)
        cur += len(s)

    if len(groups) == 1:
        return [("whole", _serialize(elem))]

    name = elem.get("name", "?")
    body_local = _local(body.tag)
    parts: List[Tuple[str, str]] = []
    for i, grp in enumerate(groups):
        label = f"part {i + 1} of {len(groups)}"
        excerpt = [
            f"<!-- {name}: {label} -->",
            f"<xsd:complexType name=\"{name}\">",
            f"  <xsd:{body_local}>",
        ]
        for c in grp:
            excerpt.append(_serialize(c).rstrip())
        excerpt += [f"  </xsd:{body_local}>", "</xsd:complexType>"]
        parts.append((label, "\n".join(excerpt)))
    return parts


def _walk_shallow(type_elem, max_lines: int = 50, indent: str = "  ") -> List[str]:
    """Flatten direct children of a complexType's body as 'name (type)' lines."""
    body = _find_body(type_elem)
    if body is None:
        return []
    lines: List[str] = []
    for el in body.findall(_xs("element")):
        n = el.get("name", "?")
        t = (el.get("type", "") or "").split(":", 1)[-1] or "?"
        lines.append(f"{indent}{n} ({t})")
        if len(lines) >= max_lines:
            break
    return lines


def _build_glossary_chunks(
    tree,
    source_file: str,
    fhash: str,
    file_size: int,
    defs: Dict[str, str],
    elements: Dict[str, Any],
) -> Tuple[List[str], List[Dict[str, Any]]]:
    """Glossary chunks for transport.xsd: one per NCPDP message under BodyType's choice,
    plus one for the schema-root <xsd:element name="Message"/>."""
    chunks: List[str] = []
    metas: List[Dict[str, Any]] = []

    root = tree.getroot()

    # 1. Schema-root <xsd:element name="Message"/>
    for child in root:
        if _local(child.tag) == "element" and child.get("name") and child.get("type"):
            name = child.get("name")
            type_name = child.get("type", "").split(":", 1)[-1]
            doc = _direct_doc(child) or "Top-level NCPDP transport message envelope."
            type_elem = elements.get(type_name)
            tree_lines = [f"{name} ({type_name})"]
            if type_elem is not None:
                tree_lines.extend(_walk_shallow(type_elem))
            text = "\n".join([
                f"Message envelope: {name} ({source_file})",
                f"Defined as complexType {type_name}"
                + (f" in {defs[type_name]}" if type_name in defs else ""),
                "",
                doc,
                "",
                "Tree:",
                *tree_lines,
            ])
            chunks.append(text)
            metas.append(_glossary_meta(
                source_file, fhash, file_size, name, type_name, text,
            ))

    # 2. Message kinds inside BodyType's choice
    body_type = None
    for ct in root.iter(_xs("complexType")):
        if ct.get("name") == "BodyType":
            body_type = ct
            break
    if body_type is None:
        return chunks, metas

    choice = body_type.find(_xs("choice"))
    if choice is None:
        return chunks, metas

    for el in choice.findall(_xs("element")):
        msg_name = el.get("name")
        msg_type = (el.get("type", "") or "").split(":", 1)[-1]
        if not msg_name or not msg_type:
            continue

        doc = _direct_doc(el)
        type_elem = elements.get(msg_type)
        tree_lines = [f"{msg_name} ({msg_type})"]
        if type_elem is not None:
            tree_lines.extend(_walk_shallow(type_elem))

        text_parts = [
            f"Message: {msg_name} ({source_file})",
            f"Defined as complexType {msg_type}"
            + (f" in {defs[msg_type]}" if msg_type in defs else ""),
        ]
        if doc:
            text_parts += ["", doc]
        text_parts += ["", "Tree:", *tree_lines]
        text = "\n".join(text_parts)

        chunks.append(text)
        metas.append(_glossary_meta(
            source_file, fhash, file_size, msg_name, msg_type, text,
        ))

    return chunks, metas


def _glossary_meta(
    source_file: str,
    fhash: str,
    file_size: int,
    msg_name: str,
    msg_type: str,
    text: str,
) -> Dict[str, Any]:
    return {
        "source":          source_file,
        "source_file":     source_file,
        "file_type":       "xsd",
        "file_size_bytes": file_size,
        "file_hash":       fhash,
        "section_heading": f"message {msg_name}",
        "chunk_index":     0,
        "total_chunks":    0,
        "chunk_position":  "whole",
        "word_count":      len(text.split()),
        "char_len":        len(text),
        "xsd_kind":        "message_glossary",
        "xsd_name":        msg_name,
        "xsd_base":        msg_type,
        "xsd_uses":        [msg_type] if msg_type else [],
        "xsd_used_by":     [],
    }


def xsd_chunks_with_meta(file_path: str) -> Tuple[List[str], List[Dict[str, Any]]]:
    """Structure-aware chunking for a single XSD file.
    One chunk per top-level simpleType / complexType / element / group / attributeGroup,
    plus glossary chunks for transport.xsd."""
    folder = os.path.dirname(os.path.abspath(file_path)) or "."
    index = _xsd_global_index(folder)
    defs = index["defs"]
    uses_by = index["uses_by"]
    elements = index["elements"]

    tree = _parse_xsd(file_path)
    root = tree.getroot()
    source_file = os.path.basename(file_path)
    file_stat = os.stat(file_path)
    fhash = _file_hash(file_path)
    file_size = file_stat.st_size

    chunks: List[str] = []
    meta_list: List[Dict[str, Any]] = []

    for child in root:
        if not isinstance(child.tag, str):
            continue
        kind = _local(child.tag)
        if kind not in TOP_KINDS:
            continue
        name = child.get("name")
        if not name:
            continue

        doc = _direct_doc(child)
        base = _get_base(child) if kind in ("simpleType", "complexType") else None
        raw_refs = _collect_refs(child)
        uses = sorted({r for r in raw_refs if r in defs and r != name})
        used_by = uses_by.get(name, [])
        enums = _enumerations(child) if kind == "simpleType" else []

        full_snippet = _serialize(child)
        # parts: list of (part_label, snippet, enum_subset_or_None)
        parts: List[Tuple[str, str, Optional[List[Dict[str, str]]]]]
        if kind == "complexType" and len(full_snippet) > SUB_CHUNK_THRESHOLD:
            parts = [(lbl, snip, None) for lbl, snip in _split_complex_type(child)]
        elif kind == "simpleType" and enums:
            slim = _slim_enum_snippet(name, base)
            whole_text = _build_chunk_text(
                kind, name, source_file, base, uses, used_by, doc, enums,
                slim, None,
            )
            if len(whole_text) > SOFT_CAP_CHARS:
                split = _split_simple_type_enums(name, enums, base)
                if split:
                    parts = [(lbl, snip, batch) for lbl, batch, snip in split]
                else:
                    parts = [("whole", slim, enums)]
            else:
                parts = [("whole", slim, enums)]
        else:
            parts = [("whole", full_snippet, enums or None)]

        for part_label, snippet, enum_subset in parts:
            # final safety: cap raw snippet so a single chunk never blows out
            # the embedding context window. Header, doc, uses, used_by, and the
            # enum bullet list still carry the indexable content.
            if len(snippet) > SOFT_CAP_CHARS:
                snippet = (
                    snippet[:SOFT_CAP_CHARS].rstrip()
                    + f"\n<!-- snippet truncated; original {len(snippet)} chars -->"
                )
            text = _build_chunk_text(
                kind=kind,
                name=name,
                source_file=source_file,
                base=base,
                uses=uses,
                used_by=used_by,
                doc=doc,
                enums=enum_subset if enum_subset is not None else [],
                snippet=snippet,
                part_label=part_label if part_label != "whole" else None,
            )
            meta: Dict[str, Any] = {
                "source":          source_file,
                "source_file":     source_file,
                "file_type":       "xsd",
                "file_size_bytes": file_size,
                "file_hash":       fhash,
                "section_heading": f"{kind} {name}",
                "chunk_index":     0,
                "total_chunks":    0,
                "chunk_position":  part_label,
                "word_count":      len(text.split()),
                "char_len":        len(text),
                "xsd_kind":        kind,
                "xsd_name":        name,
                "xsd_base":        base,
                "xsd_uses":        uses,
                "xsd_used_by":     used_by,
            }
            if enum_subset:
                meta["enumeration_values"] = enum_subset
            chunks.append(text)
            meta_list.append(meta)

    if source_file.lower() == "transport.xsd":
        gloss_chunks, gloss_metas = _build_glossary_chunks(
            tree, source_file, fhash, file_size, defs, elements,
        )
        chunks.extend(gloss_chunks)
        meta_list.extend(gloss_metas)

    total = len(chunks)
    for i, m in enumerate(meta_list):
        m["chunk_index"] = i
        m["total_chunks"] = total

    return chunks, meta_list


# ══════════════════════════════════════════════════════════════════════════════
#  Legacy helpers (kept for backward compat, not used by current pipeline)
# ══════════════════════════════════════════════════════════════════════════════

def extract_text(file_path: str) -> str:
    chunks, _ = paragraph_chunks_with_meta(file_path)
    return "\n\n".join(chunks)


def paragraph_chunks(text: str, min_chars: int = 200, max_chars: int = 1500) -> List[str]:
    text = text.replace("\r\n", "\n")
    raw = [p.strip() for p in re.split(r"\n\s*\n+", text) if p.strip()]
    merged: List[str] = []
    buf = ""
    for p in raw:
        if len(buf) + len(p) + 1 < min_chars:
            buf = (buf + "\n\n" + p).strip() if buf else p
            continue
        if buf:
            merged.append(buf)
            buf = ""
        if len(p) <= max_chars:
            merged.append(p)
        else:
            sentences = re.split(r"(?<=[.!?])\s+", p)
            cur = ""
            for s in sentences:
                if len(cur) + len(s) + 1 > max_chars and cur:
                    merged.append(cur.strip())
                    cur = s
                else:
                    cur = (cur + " " + s).strip()
            if cur:
                merged.append(cur.strip())
    if buf:
        merged.append(buf)
    return merged

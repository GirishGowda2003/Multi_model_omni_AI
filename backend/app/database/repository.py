"""All persistence in one place. Every read of user data is scoped by owner_id, so one
API-key holder can never see another's conversations, files, documents or approvals."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from sqlalchemy import Integer, func, or_, select, update
from sqlalchemy.orm import sessionmaker

from app.database.models import AgentRun, Approval, Conversation, Document, Message, TopicFaq, Upload


def _conv(c: Conversation, *, message_count: int = 0, preview: str = "") -> dict:
    return {
        "id": c.id,
        "title": c.title,
        "topic": c.topic,
        "summary": c.summary,
        "pinned": bool(c.pinned),
        "message_count": message_count,
        "preview": preview,
        "created_at": c.created_at,
        "updated_at": c.updated_at,
    }


def _faq(f: TopicFaq) -> dict:
    return {
        "id": f.id,
        "topic": f.topic,
        "question": f.question,
        "answer": f.answer,
        "conversation_id": f.conversation_id,
        "hits": f.hits,
        "created_at": f.created_at,
    }


def _msg(m: Message) -> dict:
    return {"id": m.id, "role": m.role, "content": m.content, "agents_used": m.agents_used or [],
            "trace": m.trace or [], "usage": m.usage or {}, "attachments": m.attachments or [],
            "meta": m.meta or {}, "created_at": m.created_at}


def _up(u: Upload) -> dict:
    return {"id": u.id, "kind": u.kind, "filename": u.original_name, "stored_name": u.stored_name,
            "mime": u.mime, "size": u.size, "sha256": u.sha256, "source": u.source, "created_at": u.created_at}


def _doc(d: Document) -> dict:
    return {"id": d.id, "upload_id": d.upload_id, "filename": d.filename, "pages": d.pages,
            "chunks": d.chunks, "created_at": d.created_at}


def _appr(a: Approval) -> dict:
    return {"id": a.id, "conversation_id": a.conversation_id, "tool": a.tool, "args": a.args,
            "status": a.status, "result": a.result, "created_at": a.created_at, "decided_at": a.decided_at}


class Repository:
    def __init__(self, sf: sessionmaker):
        self.sf = sf

    # ---- conversations / messages --------------------------------------------------
    def get_or_create_conversation(self, owner: str, conv_id: str, title: str = "New chat") -> dict | None:
        """Returns None if the id exists but belongs to someone else."""
        with self.sf() as s, s.begin():
            c = s.get(Conversation, conv_id)
            if c is None:
                c = Conversation(id=conv_id, owner_id=owner, title=title[:200])
                s.add(c)
                s.flush()
            elif c.owner_id != owner:
                return None
            return _conv(c)

    def get_conversation(self, owner: str, conv_id: str) -> dict | None:
        with self.sf() as s:
            c = s.get(Conversation, conv_id)
            return _conv(c) if c and c.owner_id == owner else None

    def list_conversations(self, owner: str, limit: int = 100, q: str | None = None,
                           pinned_only: bool = False) -> list[dict]:
        with self.sf() as s:
            stmt = select(Conversation).where(Conversation.owner_id == owner)
            if pinned_only:
                stmt = stmt.where(Conversation.pinned.is_(True))
            if q and q.strip():
                term = f"%{q.strip()}%"
                msg_match = select(Message.conversation_id).where(Message.content.ilike(term))
                stmt = stmt.where(or_(
                    Conversation.title.ilike(term),
                    Conversation.topic.ilike(term),
                    Conversation.id.in_(msg_match),
                ))
            rows = s.scalars(
                stmt.order_by(Conversation.pinned.desc(), Conversation.updated_at.desc()).limit(limit)
            ).all()
            if not rows:
                return []
            ids = [c.id for c in rows]
            counts = dict(s.execute(
                select(Message.conversation_id, func.count(Message.id))
                .where(Message.conversation_id.in_(ids))
                .group_by(Message.conversation_id)
            ).all())
            # Latest message preview per conversation
            latest_ids = dict(s.execute(
                select(Message.conversation_id, func.max(Message.id))
                .where(Message.conversation_id.in_(ids))
                .group_by(Message.conversation_id)
            ).all())
            previews: dict[str, str] = {}
            if latest_ids:
                for m in s.scalars(select(Message).where(Message.id.in_(list(latest_ids.values())))).all():
                    previews[m.conversation_id] = " ".join((m.content or "").split())[:110]
            return [_conv(c, message_count=int(counts.get(c.id, 0)), preview=previews.get(c.id, "")) for c in rows]

    def update_conversation(self, owner: str, conv_id: str, *, title: str | None = None,
                            pinned: bool | None = None, topic: str | None = None,
                            summary: str | None = None) -> dict | None:
        values: dict[str, Any] = {}
        if title is not None:
            values["title"] = title[:200]
        if pinned is not None:
            values["pinned"] = bool(pinned)
        if topic is not None:
            values["topic"] = topic.strip()[:120] or None
        if summary is not None:
            values["summary"] = summary[:4000]
        with self.sf() as s, s.begin():
            if values:
                r = s.execute(update(Conversation).where(Conversation.id == conv_id, Conversation.owner_id == owner)
                              .values(**values))
                if r.rowcount == 0:
                    return None
            c = s.get(Conversation, conv_id)
            return _conv(c) if c and c.owner_id == owner else None

    def rename_conversation(self, owner: str, conv_id: str, title: str) -> bool:
        return self.update_conversation(owner, conv_id, title=title) is not None

    def delete_conversation(self, owner: str, conv_id: str) -> bool:
        with self.sf() as s, s.begin():
            c = s.get(Conversation, conv_id)
            if not c or c.owner_id != owner:
                return False
            s.delete(c)
            return True

    def add_message(self, conv_id: str, role: str, content: str, **extra: Any) -> dict:
        with self.sf() as s, s.begin():
            m = Message(conversation_id=conv_id, role=role, content=content, **extra)
            s.add(m)
            s.execute(update(Conversation).where(Conversation.id == conv_id).values(updated_at=datetime.now(timezone.utc)))
            s.flush()
            return _msg(m)

    def get_messages(self, conv_id: str, limit: int | None = None) -> list[dict]:
        with self.sf() as s:
            q = select(Message).where(Message.conversation_id == conv_id)
            if limit:  # most recent `limit` messages, returned oldest-first
                rows = list(reversed(s.scalars(q.order_by(Message.id.desc()).limit(limit)).all()))
            else:
                rows = s.scalars(q.order_by(Message.id)).all()
            return [_msg(m) for m in rows]

    def rewind_last_turn(self, owner: str, conv_id: str) -> dict | None:
        """Delete the last user turn (and every assistant message after it); return that user message
        so it can be re-sent. Used by 'Regenerate' so history never accumulates duplicate turns."""
        with self.sf() as s, s.begin():
            c = s.get(Conversation, conv_id)
            if not c or c.owner_id != owner:
                return None
            msgs = s.scalars(select(Message).where(Message.conversation_id == conv_id).order_by(Message.id)).all()
            idx = next((i for i in range(len(msgs) - 1, -1, -1) if msgs[i].role == "user"), None)
            if idx is None:
                return None
            user = msgs[idx]
            out = {"message": user.content, "attachment_ids": [a.get("id") for a in (user.attachments or []) if a.get("id")]}
            for m in msgs[idx:]:
                s.delete(m)
            return out

    def set_title_if_default(self, conv_id: str, title: str) -> None:
        with self.sf() as s, s.begin():
            s.execute(update(Conversation).where(Conversation.id == conv_id, Conversation.title == "New chat")
                      .values(title=title[:60]))

    # ---- uploads -------------------------------------------------------------------
    def create_upload(self, **kw: Any) -> dict:
        with self.sf() as s, s.begin():
            u = Upload(**kw)
            s.add(u)
            s.flush()
            return _up(u)

    def get_upload(self, owner: str, upload_id: str) -> dict | None:
        with self.sf() as s:
            u = s.get(Upload, upload_id)
            return _up(u) if u and u.owner_id == owner else None

    def delete_upload(self, owner: str, upload_id: str) -> dict | None:
        with self.sf() as s, s.begin():
            u = s.get(Upload, upload_id)
            if not u or u.owner_id != owner:
                return None
            d = _up(u)
            s.delete(u)
            return d

    # ---- documents -----------------------------------------------------------------
    def create_document(self, **kw: Any) -> dict:
        with self.sf() as s, s.begin():
            d = Document(**kw)
            s.add(d)
            s.flush()
            return _doc(d)

    def list_documents(self, owner: str) -> list[dict]:
        with self.sf() as s:
            return [_doc(d) for d in s.scalars(select(Document).where(Document.owner_id == owner)
                                               .order_by(Document.created_at.desc())).all()]

    def get_document(self, owner: str, doc_id: str) -> dict | None:
        with self.sf() as s:
            d = s.get(Document, doc_id)
            return _doc(d) if d and d.owner_id == owner else None

    def delete_document(self, owner: str, doc_id: str) -> dict | None:
        with self.sf() as s, s.begin():
            d = s.get(Document, doc_id)
            if not d or d.owner_id != owner:
                return None
            out = _doc(d)
            s.delete(d)
            return out

    # ---- approvals -----------------------------------------------------------------
    def create_approval(self, **kw: Any) -> dict:
        with self.sf() as s, s.begin():
            a = Approval(**kw)
            s.add(a)
            s.flush()
            return _appr(a)

    def get_approval(self, owner: str, approval_id: str) -> dict | None:
        with self.sf() as s:
            a = s.get(Approval, approval_id)
            return _appr(a) if a and a.owner_id == owner else None

    def list_approvals(self, owner: str, status: str | None = None) -> list[dict]:
        with self.sf() as s:
            q = select(Approval).where(Approval.owner_id == owner)
            if status:
                q = q.where(Approval.status == status)
            return [_appr(a) for a in s.scalars(q.order_by(Approval.created_at.desc())).all()]

    def claim_approval(self, owner: str, approval_id: str, new_status: str) -> bool:
        """Atomically move pending -> new_status. Returns False if already decided (no double execution)."""
        with self.sf() as s, s.begin():
            r = s.execute(update(Approval).where(Approval.id == approval_id, Approval.owner_id == owner,
                                                 Approval.status == "pending")
                          .values(status=new_status, decided_at=datetime.now(timezone.utc)))
            return r.rowcount == 1

    def finish_approval(self, approval_id: str, status: str, result: str) -> None:
        with self.sf() as s, s.begin():
            s.execute(update(Approval).where(Approval.id == approval_id).values(status=status, result=result))

    # ---- observability ---------------------------------------------------------------
    def add_agent_runs(self, rows: list[dict]) -> None:
        if not rows:
            return
        with self.sf() as s, s.begin():
            s.add_all([AgentRun(**r) for r in rows])

    def agent_stats(self, owner: str) -> list[dict]:
        with self.sf() as s:
            q = (select(AgentRun.agent, func.count(AgentRun.id), func.avg(AgentRun.latency_ms),
                        func.max(AgentRun.latency_ms), func.sum(AgentRun.tokens),
                        func.sum(func.cast(AgentRun.status == "error", Integer)))
                 .where(AgentRun.owner_id == owner).group_by(AgentRun.agent))
            return [{"agent": a, "runs": n, "avg_latency_ms": round(avg or 0, 1), "max_latency_ms": round(mx or 0, 1),
                     "tokens": int(tok or 0), "errors": int(err or 0),
                     "error_rate": round((err or 0) / n, 3) if n else 0.0}
                    for a, n, avg, mx, tok, err in s.execute(q).all()]

    def usage_totals(self, owner: str) -> dict:
        with self.sf() as s:
            msgs = s.scalars(select(Message).join(Conversation).where(
                Conversation.owner_id == owner, Message.role == "assistant")).all()
            tot = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "responses": len(msgs)}
            for m in msgs:
                for k in ("input_tokens", "output_tokens", "total_tokens"):
                    tot[k] += int((m.usage or {}).get(k, 0))
            return tot

    def dashboard_counts(self, owner: str) -> dict:
        with self.sf() as s:
            convs = s.scalar(select(func.count(Conversation.id)).where(Conversation.owner_id == owner)) or 0
            pinned = s.scalar(select(func.count(Conversation.id)).where(
                Conversation.owner_id == owner, Conversation.pinned.is_(True))) or 0
            messages = s.scalar(select(func.count(Message.id)).join(Conversation).where(
                Conversation.owner_id == owner)) or 0
            docs = s.scalar(select(func.count(Document.id)).where(Document.owner_id == owner)) or 0
            chunks = s.scalar(select(func.sum(Document.chunks)).where(Document.owner_id == owner)) or 0
            faqs = s.scalar(select(func.count(TopicFaq.id)).where(TopicFaq.owner_id == owner)) or 0
            pending_approvals = s.scalar(select(func.count(Approval.id)).where(
                Approval.owner_id == owner, Approval.status == "pending")) or 0
            return {
                "conversations": int(convs),
                "pinned_conversations": int(pinned),
                "messages": int(messages),
                "documents": int(docs),
                "document_chunks": int(chunks),
                "topic_faqs": int(faqs),
                "pending_approvals": int(pending_approvals),
            }

    # ---- topic FAQs ------------------------------------------------------------------
    def create_faq(self, *, id: str, owner_id: str, topic: str, question: str, answer: str,
                   conversation_id: str | None = None) -> dict:
        with self.sf() as s, s.begin():
            f = TopicFaq(
                id=id, owner_id=owner_id, topic=topic.strip()[:120] or "General",
                question=question.strip(), answer=answer.strip(), conversation_id=conversation_id,
            )
            s.add(f)
            s.flush()
            return _faq(f)

    def get_faq(self, owner: str, faq_id: str) -> dict | None:
        with self.sf() as s:
            f = s.get(TopicFaq, faq_id)
            return _faq(f) if f and f.owner_id == owner else None

    def list_faqs(self, owner: str, topic: str | None = None, limit: int = 100) -> list[dict]:
        with self.sf() as s:
            stmt = select(TopicFaq).where(TopicFaq.owner_id == owner)
            if topic and topic.strip():
                stmt = stmt.where(TopicFaq.topic.ilike(topic.strip()))
            rows = s.scalars(stmt.order_by(TopicFaq.hits.desc(), TopicFaq.created_at.desc()).limit(limit)).all()
            return [_faq(f) for f in rows]

    def list_faq_topics(self, owner: str) -> list[dict]:
        with self.sf() as s:
            rows = s.execute(
                select(TopicFaq.topic, func.count(TopicFaq.id), func.sum(TopicFaq.hits))
                .where(TopicFaq.owner_id == owner)
                .group_by(TopicFaq.topic)
                .order_by(func.count(TopicFaq.id).desc())
            ).all()
            return [{"topic": t, "count": int(c), "hits": int(h or 0)} for t, c, h in rows]

    def increment_faq_hit(self, owner: str, faq_id: str) -> None:
        with self.sf() as s, s.begin():
            s.execute(update(TopicFaq).where(TopicFaq.id == faq_id, TopicFaq.owner_id == owner)
                      .values(hits=TopicFaq.hits + 1))

    def delete_faq(self, owner: str, faq_id: str) -> bool:
        with self.sf() as s, s.begin():
            f = s.get(TopicFaq, faq_id)
            if not f or f.owner_id != owner:
                return False
            s.delete(f)
            return True


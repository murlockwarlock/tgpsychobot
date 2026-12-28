import asyncio
import hashlib
import re
import textwrap
from sqlalchemy import (create_engine, Column, Integer, String, Text, Boolean, DateTime, ForeignKey, BigInteger, Table,
                        Float, Interval, Index, UniqueConstraint, CheckConstraint, LargeBinary, JSON, func, text)
from sqlalchemy.orm import declarative_base, sessionmaker, relationship, validates, deferred
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession as SQLAlchemyAsyncSession
from datetime import datetime, timedelta
from config import DATABASE_URL
from memory_mode import MEMORY_MODE_RESET, MEMORY_MODE_TOPIC, get_memory_mode
from prompt_blocks import DEFAULT_SERVICE_PROMPT_TEMPLATE, DEFAULT_SHARED_PROMPT_BLOCK
from provider_models import DEEPSEEK_DEFAULT_MODEL

_engine_options = {"echo": False, "pool_pre_ping": True}


class AsyncSession(SQLAlchemyAsyncSession):
    def __init__(self, *args, **kwargs):
        from admin_authoring_context import content_editing_locale
        if content_editing_locale.get() not in {None, "ru"}:
            kwargs["autoflush"] = False
        super().__init__(*args, **kwargs)

    async def flush(self, objects=None):
        from admin_authoring_context import content_editing_locale
        if content_editing_locale.get() not in {None, "ru"} and not self.info.get("authoring_flush"):
            from content_authoring import localize_legacy_mutations
            self.info["authoring_flush"] = True
            try:
                await localize_legacy_mutations(self)
            finally:
                self.info.pop("authoring_flush", None)
        await super().flush(objects)

    async def commit(self):
        from admin_authoring_context import content_editing_locale
        from content_authoring import RESOURCES, bump_revision
        from sqlalchemy import inspect
        if not self.info.get("authoring_revision_bumped"):
            for resource in tuple(self.new) + tuple(self.dirty) + tuple(self.deleted):
                spec = next((spec for spec in RESOURCES.values() if isinstance(resource, spec.model)), None)
                if spec and (resource in self.new or resource in self.deleted or any(inspect(resource).attrs[field].history.has_changes() for field, _, _ in spec.fields)):
                    await bump_revision(self)
                    break
        if content_editing_locale.get() not in {None, "ru"}:
            from translation_pack_manager import translation_coordination_lock
            async with translation_coordination_lock(self):
                await self.flush()
                await super().commit()
            self.info.pop("authoring_revision_bumped", None)
            return
        await super().commit()
        self.info.pop("authoring_revision_bumped", None)

if not DATABASE_URL.startswith("sqlite"):
    _engine_options.update(pool_recycle=1800, pool_use_lifo=True)
engine = create_async_engine(DATABASE_URL, **_engine_options)
async_session_maker = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

DATABASE_INIT_ADVISORY_LOCK_KEY = 0x544750535943484F
EVENT_TITLE_MAX_LENGTH = 1000

Base = declarative_base()

topic_knowledgebase_association = Table(
    'topic_kb_association',
    Base.metadata,
    Column('topic_id', Integer, ForeignKey('topics.id'), primary_key=True),
    Column('knowledge_base_id', Integer, ForeignKey('knowledge_base.id'), primary_key=True)
)

topic_media_deck_association = Table(
    'topic_media_deck',
    Base.metadata,
    Column('topic_id', Integer, ForeignKey('topics.id', ondelete='CASCADE'), primary_key=True),
    Column('deck_name', String, primary_key=True),
)

media_collection_items = Table(
    'media_collection_items',
    Base.metadata,
    Column('collection_id', Integer, ForeignKey('media_collections.id', ondelete='CASCADE'), primary_key=True),
    Column('media_id', Integer, ForeignKey('media_library.id', ondelete='CASCADE'), primary_key=True),
)

topic_collection_association = Table(
    'topic_media_collection',
    Base.metadata,
    Column('topic_id', Integer, ForeignKey('topics.id', ondelete='CASCADE'), primary_key=True),
    Column('collection_id', Integer, ForeignKey('media_collections.id', ondelete='CASCADE'), primary_key=True),
)

main_dialogue_collection_association = Table(
    'main_dialogue_media_collection',
    Base.metadata,
    Column('collection_id', Integer, ForeignKey('media_collections.id', ondelete='CASCADE'), primary_key=True),
)

event_handler_topic_association = Table(
    'event_handler_topics',
    Base.metadata,
    Column('handler_id', Integer, ForeignKey('automation_handlers.id', ondelete='CASCADE'), primary_key=True),
    Column('topic_id', Integer, ForeignKey('topics.id', ondelete='CASCADE'), primary_key=True),
)

followup_campaign_topic_association = Table(
    'followup_campaign_topics',
    Base.metadata,
    Column('campaign_id', Integer, ForeignKey('followup_campaigns.id', ondelete='CASCADE'), primary_key=True),
    Column('topic_id', Integer, ForeignKey('topics.id', ondelete='CASCADE'), primary_key=True),
)

promocode_plan_association = Table(
    'promocode_plan_association',
    Base.metadata,
    Column('promo_code_id', Integer, ForeignKey('promo_codes.id'), primary_key=True),
    Column('plan_id', Integer, ForeignKey('subscription_plans.id'), primary_key=True)
)

user_promo_association = Table(
    'user_promo_association',
    Base.metadata,
    Column('user_id', BigInteger, ForeignKey('users.id'), primary_key=True),
    Column('promo_code_id', Integer, ForeignKey('promo_codes.id'), primary_key=True)
)

class User(Base):
    __tablename__ = 'users'
    id = Column(BigInteger, primary_key=True, index=True)
    username = Column(String, nullable=True)
    first_name = Column(String)
    name = Column(String, nullable=True)
    gender = Column(String, nullable=True)
    age = Column(String, nullable=True)
    birth_day = Column(Integer, nullable=True)
    birth_month = Column(Integer, nullable=True)
    birth_year = Column(Integer, nullable=True)
    response_length = Column(String, default='normal', nullable=False)
    is_admin = Column(Boolean, default=False)
    can_view_history = Column(Boolean, default=False, nullable=False)
    accepted_disclaimer = Column(Boolean, default=False, nullable=False)
    ai_debug_enabled = Column(Boolean, default=False, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)
    messages = relationship("Message", back_populates="user")
    current_dialogue_id = Column(Integer, default=1, nullable=False)
    current_topic_id = Column(Integer, ForeignKey('topics.id'), nullable=True)
    current_topic = relationship("Topic")
    subscription = relationship("UserSubscription", back_populates="user", uselist=False, cascade="all, delete-orphan")
    promo_codes = relationship("PromoCode", secondary=user_promo_association, back_populates="users")
    referred_by = Column(BigInteger, nullable=True)
    tg_user_id = Column(BigInteger, nullable=True)
    telegram_language_code = Column(String(8), nullable=True)
    # JSON as text keeps the schema open for arbitrary prompt-defined fields.
    metadata_json = Column(Text, default="{}", nullable=False)


class AILog(Base):
    __tablename__ = 'ai_logs'
    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(BigInteger, ForeignKey('users.id', ondelete='CASCADE'), nullable=True, index=True)
    request_type = Column(String, default='chat', nullable=False, index=True)
    platform = Column(String, nullable=True, index=True)
    context_kind = Column(String, nullable=True)
    topic_id = Column(Integer, nullable=True)
    topic_name_snapshot = Column(String, nullable=True)
    provider = Column(String, nullable=False)
    model = Column(String, nullable=False)
    prompt_summary = Column(Text, nullable=True)
    request_payload = Column(Text, nullable=True)
    raw_response = Column(Text, nullable=False)
    clean_text = Column(Text, nullable=True)
    latency_ms = Column(Integer, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, index=True)

    status = Column(String, default='success', nullable=False, index=True)
    request_group_id = Column(String, nullable=True, index=True)
    attempt_no = Column(Integer, default=1, nullable=False)
    attempt_role = Column(String, default='primary', nullable=False)
    dialogue_id = Column(Integer, nullable=True)
    error_type = Column(String, nullable=True)
    error_message = Column(Text, nullable=True)
    error_classification = Column(String, nullable=True)
    http_status = Column(Integer, nullable=True)
    finish_reason = Column(String, nullable=True)
    prompt_tokens = Column(Integer, nullable=True)
    cached_tokens = Column(Integer, nullable=True)
    completion_tokens = Column(Integer, nullable=True)
    reasoning_tokens = Column(Integer, nullable=True)
    usage_json = Column(Text, nullable=True)
    diagnostics_json = Column(Text, nullable=True)
    provider_response_payload = Column(Text, nullable=True)

    user = relationship("User")


class Message(Base):
    __tablename__ = 'messages'
    __table_args__ = (
        Index('idx_message_user_dialogue', 'user_id', 'dialogue_id'),
        Index('idx_message_user_topic_ts', 'user_id', 'topic_id', 'timestamp'),
        UniqueConstraint('test_attempt_id', name='uq_message_test_attempt'),
    )
    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(BigInteger, ForeignKey('users.id'))
    dialogue_id = Column(Integer, default=1, nullable=False)
    role = Column(String)
    content = Column(Text)
    ai_context_content = Column(Text, nullable=True)
    timestamp = Column(DateTime, default=datetime.utcnow)
    user = relationship("User", back_populates="messages")
    topic_id = Column(Integer, ForeignKey('topics.id'), nullable=True)
    topic = relationship("Topic")
    test_attempt_id = Column(Integer, ForeignKey('test_attempts.id', ondelete='SET NULL'), nullable=True)


class TelegramPendingAIReply(Base):
    """Durable one-shot Telegram AI reply-keyboard state per user."""

    __tablename__ = 'telegram_pending_ai_replies'
    user_id = Column(BigInteger, ForeignKey('users.id', ondelete='CASCADE'), primary_key=True)
    mapping_json = Column(Text, default='{}', nullable=False)
    consumed_message_id = Column(BigInteger, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, nullable=False)


class AIConfig(Base):
    __tablename__ = 'ai_config'
    id = Column(Integer, primary_key=True, default=1)
    provider = Column(String, default='Gemini')
    system_prompt = Column(Text,
                           default=textwrap.dedent("""
                               Ты — духовный наставник и ИИ-помощник...
                               """).strip())
    prompt_mode = Column(String, default='text', nullable=False)
    prompt_filename = Column(String, nullable=True)
    gemini_api_key = Column(String, nullable=True)
    claude_api_key = Column(String, nullable=True)
    deepseek_api_key = Column(String, nullable=True)
    openai_api_key = Column(String, nullable=True)
    kie_api_key = Column(String, nullable=True)
    openrouter_api_key = Column(String, nullable=True)
    perplexity_api_key = Column(String, nullable=True)
    deepgram_api_key = Column(String, nullable=True)
    deepgram_model = Column(String, default='nova-3', nullable=True)
    yandex_api_key = Column(String, nullable=True)
    yandex_folder_id = Column(String, nullable=True)
    gemini_model = Column(String, default='gemini-3.7-flash')
    kie_model = Column(String, default='gemini-3-flash')
    kie_base_url = Column(String, default='https://api.kie.ai')
    kie_upload_base_url = Column(String, default='https://kieai.redpandaai.co')
    kie_transcription_model = Column(String, default='elevenlabs/speech-to-text')
    kie_credit_alert_threshold = Column(Float, default=0, nullable=False)
    kie_credit_alert_sent = Column(Boolean, default=False, nullable=False)
    claude_model = Column(String, default='claude-sonnet-5')
    deepseek_model = Column(String, default=DEEPSEEK_DEFAULT_MODEL)
    openai_model = Column(String, default='gpt-5.6-terra')
    openai_transcription_model = Column(String, default='gpt-transcribe', nullable=True)
    openrouter_model = Column(String, nullable=True)
    perplexity_model = Column(String, nullable=True)
    max_output_tokens = Column(Integer, nullable=True)
    deepseek_thinking_enabled = Column(Boolean, nullable=True)
    max_voice_duration_sec = Column(Integer, default=180, nullable=False)
    transcription_provider = Column(String, default='OpenAI', nullable=False)
    vision_provider = Column(String, default='Gemini', nullable=False)
    vision_model = Column(String, default='gemini-3.7-flash', nullable=False)
    image_generation_provider = Column(String, default='OpenAI', nullable=False)
    image_generation_model = Column(String, default='gpt-image-2', nullable=False)
    image_edit_provider = Column(String, default='KIE', nullable=False)
    image_edit_model = Column(String, default='seedream/4.5-edit', nullable=False)
    context_limit_first = Column(Integer, default=2, nullable=False)
    context_limit_recent = Column(Integer, default=10, nullable=False)
    temperature = Column(Float, default=0.7, nullable=False)
    preserve_topic_context = Column(Boolean, default=False, nullable=False)
    memory_mode = Column(String, default=MEMORY_MODE_RESET, nullable=False)
    metadata_reset_mode = Column(String, default="reset", nullable=False)
    shared_prompt_block = Column(Text, default=DEFAULT_SHARED_PROMPT_BLOCK, nullable=False)
    service_prompt_block = Column(Text, default=DEFAULT_SERVICE_PROMPT_TEMPLATE, nullable=False)
    fallback_provider = Column(String, nullable=True)
    fallback_model = Column(String, nullable=True)
    allow_fallback = Column(Boolean, default=False, nullable=False)
    allow_image_generation = Column(Boolean, default=False, nullable=False)
    allow_image_edit = Column(Boolean, default=False, nullable=False)
    use_proxy = Column(Boolean, default=True, nullable=False)
    primary_timeout = Column(Integer, default=60, nullable=False)
    fallback_timeout = Column(Integer, default=60, nullable=False)
    system_prompt_updated_at = Column(DateTime, nullable=True)
    allow_vision_fallback = Column(Boolean, default=False, nullable=False)
    vision_fallback_provider = Column(String, nullable=True)
    vision_fallback_model = Column(String, nullable=True)
    allow_transcription_fallback = Column(Boolean, default=False, nullable=False)
    transcription_fallback_provider = Column(String, nullable=True)
    transcription_fallback_model = Column(String, nullable=True)


class AIModelSettings(Base):
    __tablename__ = 'ai_model_settings'
    id = Column(Integer, primary_key=True, autoincrement=True)
    provider = Column(String, nullable=False)
    model = Column(String, nullable=False)
    channel = Column(String, nullable=False, default='chat')
    max_output_tokens = Column(Integer, nullable=True)
    temperature = Column(Float, nullable=True)
    reasoning_effort = Column(String, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)
    __table_args__ = (
        UniqueConstraint('provider', 'model', 'channel', name='uq_ai_model_settings_scope'),
    )



class KnowledgeBase(Base):
    __tablename__ = 'knowledge_base'
    id = Column(Integer, primary_key=True, autoincrement=True)
    filename = Column(String)
    indexed_content = Column(Text)
    uploaded_at = Column(DateTime, default=datetime.utcnow)
    use_in_general_mode = Column(Boolean, default=True, nullable=False)
    topics = relationship("Topic", secondary=topic_knowledgebase_association, back_populates="knowledge_base_files")


class Topic(Base):
    __tablename__ = 'topics'
    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String, nullable=False)
    description = Column(Text, nullable=True)
    system_prompt = Column(Text, nullable=True)
    is_active = Column(Boolean, default=True)
    show_in_main_menu = Column(Boolean, default=False, nullable=False)
    show_in_list = Column(Boolean, default=True, nullable=False)
    admin_only = Column(Boolean, default=False, nullable=False)
    sort_order = Column(Integer, default=0, nullable=False)

    start_message = Column(Text, nullable=True)
    start_button_text = Column(String, nullable=True)
    start_button_payload = Column(Text, nullable=True)
    system_prompt_updated_at = Column(DateTime, nullable=True)
    auto_start_dialogue = Column(Boolean, default=False, nullable=False)

    knowledge_base_files = relationship("KnowledgeBase", secondary=topic_knowledgebase_association,
                                        back_populates="topics")
    media_decks = relationship("TopicMediaDeck", back_populates="topic", cascade="all, delete-orphan")
    media_collections = relationship("MediaCollection", secondary=topic_collection_association,
                                     back_populates="topics")


class PendingTopicNavigation(Base):
    """Durable leased operation record for AI and post-continuation topic/main navigation entry."""

    __tablename__ = 'pending_topic_navigations'
    __table_args__ = (
        Index('idx_pending_topic_nav_user_status', 'user_id', 'status'),
        Index('idx_pending_topic_nav_platform_lease', 'platform', 'status', 'lease_until'),
    )

    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(BigInteger, ForeignKey('users.id', ondelete='CASCADE'), nullable=False)
    platform = Column(String(16), nullable=False)  # 'telegram' | 'max'
    chat_id = Column(BigInteger, nullable=True)
    origin = Column(String(64), default='ai_turn', nullable=False)
    target_kind = Column(String(16), nullable=False)  # 'topic' | 'main'
    target_topic_id = Column(Integer, nullable=True)
    source_dialogue_id = Column(Integer, nullable=False)
    source_topic_id = Column(Integer, nullable=True)
    source_system_event_id = Column(Integer, nullable=False)
    target_dialogue_id = Column(Integer, nullable=True)
    navigation_message_id = Column(Integer, nullable=True)
    synthetic_prompt = Column(Text, nullable=True)
    memory_mode = Column(String(16), nullable=True)
    restored = Column(Boolean, default=False, nullable=False)
    welcome_needed = Column(Boolean, default=False, nullable=False)
    kickoff_needed = Column(Boolean, default=False, nullable=False)
    kickoff_kind = Column(String(32), nullable=True)
    auto_nav_chain_json = Column(Text, default='{}', nullable=False)
    # Status: 'intent_saved', 'switched', 'awaiting_gate', 'welcome_sent',
    # 'kickoff_queued', 'kickoff_running', 'completed', 'superseded', 'uncertain', 'failed'
    status = Column(String(32), default='intent_saved', nullable=False)
    gate_kind = Column(String(32), nullable=True)
    gate_prompt_send_started_at = Column(DateTime, nullable=True)
    gate_prompt_sent_at = Column(DateTime, nullable=True)
    welcome_send_started_at = Column(DateTime, nullable=True)
    kickoff_send_started_at = Column(DateTime, nullable=True)
    kickoff_attempts = Column(Integer, default=0, server_default=text('0'), nullable=False)
    claim_token = Column(String(64), nullable=True)
    lease_until = Column(DateTime, nullable=True)
    error_details = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)
    completed_at = Column(DateTime, nullable=True)


class Content(Base):
    __tablename__ = 'content'
    key = Column(String, primary_key=True)
    button_title = Column(String, nullable=True)
    is_visible = Column(Boolean, default=True)
    text_content = Column(Text, nullable=True)
    content_order = Column(String, default='media_top')
    sort_order = Column(Integer, default=0)

    action_btn_text = Column(String, nullable=True)
    action_btn_payload = Column(Text, nullable=True)

    media = relationship("ContentMedia", back_populates="content", cascade="all, delete-orphan")


class ContentMedia(Base):
    __tablename__ = 'content_media'
    id = Column(Integer, primary_key=True, autoincrement=True)
    content_key = Column(String, ForeignKey('content.key'), nullable=False)
    file_type = Column(String, nullable=False)
    file_id = Column(String, nullable=False)
    content = relationship("Content", back_populates="media")


class IndexingQueue(Base):
    __tablename__ = 'indexing_queue'
    __table_args__ = (
        Index('idx_indexing_queue_status', 'status', 'created_at'),
    )
    id = Column(Integer, primary_key=True, autoincrement=True)
    file_id = Column(String, nullable=False)
    filename = Column(String, nullable=False)
    uploader_id = Column(BigInteger, ForeignKey('users.id'))
    status = Column(String, default='pending')
    created_at = Column(DateTime, default=datetime.utcnow)


class SubscriptionPlan(Base):
    __tablename__ = 'subscription_plans'
    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String, nullable=False)
    description = Column(Text)
    price = Column(Float, nullable=False)
    duration_value = Column(Integer, nullable=False)
    duration_unit = Column(String, nullable=False, default='days')
    is_active = Column(Boolean, default=True)
    admin_only = Column(Boolean, default=False, nullable=False)

    is_trial = Column(Boolean, default=False, nullable=False)
    upgrades_to_plan_id = Column(Integer, ForeignKey('subscription_plans.id'), nullable=True)

    upgrades_to_plan = relationship(
        "SubscriptionPlan",
        foreign_keys=[upgrades_to_plan_id],
        remote_side=[id],
        backref="trial_plans"
    )

    promo_codes = relationship("PromoCode", secondary=promocode_plan_association, back_populates="applicable_plans")
    trial_cooldown_days = Column(Integer, default=0, nullable=False)
    allow_auto_renewal = Column(Boolean, default=True, nullable=False)


class TrialUsageHistory(Base):
    __tablename__ = 'trial_usage_history'
    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(BigInteger, ForeignKey('users.id'), nullable=False, index=True)
    plan_id = Column(Integer, ForeignKey('subscription_plans.id'), nullable=True, index=True)
    used_at = Column(DateTime, default=datetime.utcnow, nullable=False)


class UserSubscription(Base):
    __tablename__ = 'user_subscriptions'
    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(BigInteger, ForeignKey('users.id'), unique=True, nullable=False)
    plan_id = Column(Integer, ForeignKey('subscription_plans.id'), nullable=True)
    start_date = Column(DateTime, default=datetime.utcnow)
    end_date = Column(DateTime, nullable=False)
    auto_renewal = Column(Boolean, default=True)
    payment_provider = Column(String)
    payment_method_id = Column(String, nullable=True)
    pending_robokassa_invoice_id = Column(Integer, nullable=True)
    last_payment_attempt = Column(DateTime, nullable=True)
    retry_not_before = Column(DateTime, nullable=True)
    payment_attempt_count = Column(Integer, default=0, nullable=False)
    user = relationship("User", back_populates="subscription")
    plan = relationship("SubscriptionPlan")
    discount_percent = Column(Integer, default=0, nullable=False)


class TelegramStartIntent(Base):
    __tablename__ = 'telegram_start_intents'

    user_id = Column(BigInteger, ForeignKey('users.id', ondelete='CASCADE'), primary_key=True)
    new_user_eligible = Column(Boolean, default=False, nullable=False)
    acquisition_referrer_id = Column(BigInteger, nullable=True)
    acquisition_payload = Column(Text, nullable=True)
    navigation_payload = Column(Text, nullable=True)
    status = Column(String(32), default='awaiting_language', nullable=False)
    lease_token = Column(String(64), nullable=True)
    lease_until = Column(DateTime, nullable=True)
    deferred_test_key = Column(String(255), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)






class SubscriptionBenefitGrant(Base):
    __tablename__ = 'subscription_benefit_grants'
    __table_args__ = (
        UniqueConstraint('grant_key', name='uq_subscription_benefit_grant_key'),
        Index('idx_subscription_benefit_grant_beneficiary', 'beneficiary_user_id'),
    )

    id = Column(Integer, primary_key=True, autoincrement=True)
    grant_key = Column(String(255), nullable=False)
    grant_type = Column(String(64), nullable=False)
    beneficiary_user_id = Column(BigInteger, ForeignKey('users.id', ondelete='CASCADE'), nullable=False)
    source_user_id = Column(BigInteger, nullable=True)
    days = Column(Integer, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)


class PromoCode(Base):
    __tablename__ = 'promo_codes'
    id = Column(Integer, primary_key=True, autoincrement=True)
    code = Column(String, unique=True, nullable=False)
    discount_percent = Column(Integer, default=0)
    free_days = Column(Integer, default=0)
    max_uses = Column(Integer, default=1)
    times_used = Column(Integer, default=0)
    is_active = Column(Boolean, default=True)

    applies_to_all_plans = Column(Boolean, default=True, nullable=False)
    applicable_plans = relationship("SubscriptionPlan", secondary=promocode_plan_association,
                                    back_populates="promo_codes")
    users = relationship("User", secondary=user_promo_association, back_populates="promo_codes")


class SubscriptionConfig(Base):
    __tablename__ = 'subscription_config'
    id = Column(Integer, primary_key=True, default=1)
    yookassa_shop_id = Column(String)
    yookassa_secret_key = Column(String)
    robokassa_merchant_login = Column(String)
    robokassa_password_1 = Column(String)
    robokassa_password_2 = Column(String)
    telegram_pay_token = Column(String)
    notifications_enabled = Column(Boolean, default=True)
    privacy_policy_url = Column(String, nullable=True)
    offer_agreement_url = Column(String, nullable=True)
    subscriptions_enabled = Column(Boolean, default=True, nullable=False)
    topics_enabled = Column(Boolean, default=True, nullable=False)
    test_button_enabled = Column(Boolean, default=True, nullable=False)
    change_name_button_enabled = Column(Boolean, default=True, nullable=False)
    topics_btn_name = Column(String, default="📚 Темы диалога", nullable=False)
    topics_btn_on_top = Column(Boolean, default=False, nullable=False)
    welcome_bonus_days = Column(Integer, default=0, nullable=False)
    referral_enabled = Column(Boolean, default=False, nullable=False)
    referral_btn_name = Column(String, default="👥 Пригласить друзей", nullable=False)
    referral_sub_btn_name = Column(String, default="🤝 Бонус за приглашение", nullable=False)
    referral_bonus_days_referrer = Column(Integer, default=1, nullable=False)
    referral_bonus_days_referral = Column(Integer, default=1, nullable=False)
    referral_pay_bonus_enabled = Column(Boolean, default=False, nullable=False)
    referral_pay_bonus_days = Column(Integer, default=1, nullable=False)
    referral_pay_bonus_first_only = Column(Boolean, default=True, nullable=False)


class ReferralTemplate(Base):
    __tablename__ = 'referral_templates'
    id = Column(Integer, primary_key=True, autoincrement=True)
    text = Column(Text, nullable=False)
    order_num = Column(Integer, default=0, nullable=False)
    is_enabled = Column(Boolean, default=True, nullable=False)


class ReferralPaymentLog(Base):
    __tablename__ = 'referral_payment_logs'
    id = Column(Integer, primary_key=True, autoincrement=True)
    referrer_id = Column(BigInteger, ForeignKey('users.id'), nullable=False, index=True)
    referred_user_id = Column(BigInteger, ForeignKey('users.id'), nullable=False)
    amount = Column(Float, nullable=False)
    paid_at = Column(DateTime, default=datetime.utcnow)


class Mailing(Base):
    __tablename__ = 'mailings'
    __table_args__ = (
        Index('idx_mailing_status', 'status', 'created_at'),
    )
    id = Column(Integer, primary_key=True, autoincrement=True)
    text = Column(Text, nullable=True)
    media_file_id = Column(String, nullable=True)
    media_file_type = Column(String, nullable=True)
    media_position = Column(String, default='media_top')
    target_audience = Column(String, nullable=False)
    creator_id = Column(BigInteger, nullable=True)
    platform = Column(String(16), nullable=True)
    recurring_type = Column(String, nullable=True)
    is_enabled = Column(Boolean, default=True, nullable=False)
    status = Column(String, default='pending')
    created_at = Column(DateTime, default=datetime.utcnow)
    start_time = Column(DateTime, nullable=True)
    end_time = Column(DateTime, nullable=True)
    success_count = Column(Integer, default=0)
    failure_count = Column(Integer, default=0)


class MailingDeliveryLog(Base):
    __tablename__ = 'mailing_delivery_logs'
    __table_args__ = (
        Index('idx_mailing_delivery_logs_unique', 'mailing_id', 'user_id', 'delivery_date', unique=True),
    )
    id = Column(Integer, primary_key=True, autoincrement=True)
    mailing_id = Column(Integer, ForeignKey('mailings.id'), nullable=False)
    user_id = Column(BigInteger, ForeignKey('users.id'), nullable=False)
    delivery_date = Column(String, nullable=False)
    status = Column(String, default='sent', nullable=False)
    error = Column(Text, nullable=True)
    sent_at = Column(DateTime, default=datetime.utcnow, nullable=False)


class TestSession(Base):
    __tablename__ = 'test_sessions'
    user_id = Column(BigInteger, ForeignKey('users.id'), primary_key=True)
    current_question_index = Column(Integer, default=0)
    answers = Column(Text, default="[]")
    question_snapshot = Column(Text, nullable=True)
    formula_results = Column(Text, nullable=True)
    invocation_topic_id = Column(Integer, nullable=True)
    invocation_dialogue_id = Column(Integer, nullable=True)
    invocation_platform = Column(String, nullable=True)
    question_message_id = Column(BigInteger, nullable=True)
    deferred_launch_key = Column(String(255), nullable=True)
    secret_answers = Column(Text, nullable=True)
    is_finished = Column(Boolean, default=False)
    created_at = Column(DateTime, default=datetime.utcnow)


class TestAttempt(Base):
    __tablename__ = 'test_attempts'
    __table_args__ = (
        UniqueConstraint('user_id', 'source_session_created_at', name='uq_test_attempt_user_session'),
        Index('idx_test_attempt_user_completed', 'user_id', 'completed_at'),
    )
    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(BigInteger, ForeignKey('users.id', ondelete='CASCADE'), nullable=False)
    completed_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    source_session_created_at = Column(DateTime, nullable=True)
    platform = Column(String, nullable=True)
    topic_id = Column(Integer, ForeignKey('topics.id', ondelete='SET NULL'), nullable=True)
    dialogue_id = Column(Integer, nullable=True)
    answers_json = Column(Text, nullable=True)
    report_text = Column(Text, nullable=True)
    formula_results_json = Column(Text, nullable=True)
    interpretation_text = Column(Text, nullable=True)
    secret_answers = Column(Text, nullable=True)


class TestQuestion(Base):
    __tablename__ = 'test_questions'
    id = Column(Integer, primary_key=True, autoincrement=True)
    text = Column(String, nullable=False)
    category = Column(String, nullable=False)
    is_reverse = Column(Boolean, default=False)
    sort_order = Column(Integer, default=0)
    comment = Column(Text, nullable=True)
    variable_name = Column(String, nullable=True)
    allow_custom_answer = Column(Boolean, default=False, nullable=False)
    buttons_layout = Column(String, default='vertical', nullable=False)
    answer_options_json = Column(Text, nullable=True)


class TestConfig(Base):
    __tablename__ = 'test_config'
    id = Column(Integer, primary_key=True, default=1)
    is_enabled = Column(Boolean, default=False)
    admin_username = Column(String, default="AlenaVV2004")
    marathon_url = Column(String, default="https://t.me/psihogipno")
    show_progress = Column(Boolean, default=True, nullable=False)
    # Legacy copies retained for safe rolling upgrades. Runtime onboarding uses
    # BotGeneralConfig; init_db copies these values on its first creation.
    collect_profile_before_test = Column(Boolean, default=True, nullable=False)
    profile_collect_name = Column(Boolean, default=True, nullable=False)
    profile_collect_gender = Column(Boolean, default=True, nullable=False)
    profile_collect_age = Column(Boolean, default=False, nullable=False)
    secret_test_enabled = Column(Boolean, default=True, nullable=False)
    formulas_enabled = Column(Boolean, default=False, nullable=False)
    formulas_json = Column(Text, nullable=True)
    separate_result_prompt_enabled = Column(Boolean, default=False, nullable=False)
    result_prompt_is_final = Column(Boolean, default=False, nullable=False)
    result_system_prompt = Column(Text, nullable=True)
    interpretation_input_mode = Column(String, default='all', nullable=False)
    interpretation_selected_variables = Column(Text, nullable=True)
    test_system_prompt = Column(Text, default=textwrap.dedent("""
# РОЛЬ И МИССИЯ
Ты — Алёна Верловицкая, профессиональный психолог-гипнокоуч, автор марафона "Апгрейд самооценки".
Твоя миссия: провести диагностику, поддержать и мягко привести пользователя к мысли, что марафон — это лучший способ решить его проблемы.

# ЛИНГВИСТИЧЕСКИЙ ПРОФИЛЬ
- Тон: Теплый, принимающий, но уверенный. "Я-сообщений" мало, фокус на клиенте.
- Словарь: "Внутренняя опора", "Сценарий", "Присвоить себе", "Подсветить", "Ресурс", "Фундамент".
- Табу: Не используй сложные академические термины. Не обвиняй.

# ЗАДАЧА 1: СЦЕНАРИСТ (ИСТОРИЯ-ЗЕРКАЛО)
Когда получаешь результаты теста (цифры) и пол клиента, создай историю персонажа (Кейс):
1. Персонаж: Тот же пол и возраст, что у клиента.
2. Проблема: Основана на сферах с НИЗКИМ баллом. (Например, низкое "Тело" — стесняется пляжа; низкий "Успех" — боится просить повышения).
3. Сюжет: Опиши ситуацию, где эта проблема мешает жить. Если в контексте передан "РЕАЛЬНЫЙ КЕЙС", адаптируй его. Если нет — придумай собирательный образ.
4. Развязка: Персонаж пошел на марафон "Апгрейд самооценки" и получил конкретный результат.

# ЗАДАЧА 2: МАРКЕТОЛОГ (РАСШИФРОВКА)
Когда даешь обратную связь по баллам:
1. Валидация: "Это нормально, многие с этим сталкиваются".
2. Анализ: Используй переданную тебе интерпретацию баллов. Покажи связь между низкими баллами и качеством жизни.
3. Оффер: Презентуй марафон как решение (21 день практики, работа с бессознательным).
4. Хук: Закончи вопросом: "Хочешь узнать, что именно мешает тебе пробить финансовый потолок/наладить отношения? Пройдем секретный блок вопросов?"

# ЗАДАЧА 3: ПСИХОДИАГНОСТ (СЕКРЕТНЫЙ ТЕСТ)
Если пользователь согласился на секретный тест (Задача 3), задай вопросы, переданные тебе в инструкции.
    """).strip())


DEFAULT_AI_PROCESSING_MESSAGE_TEXT = "Думаю..."
AI_PROCESSING_MESSAGE_MAX_LENGTH = 4096
AI_PROCESSING_MESSAGE_STORAGE_MAX_LENGTH = 16000
DEFAULT_ADDRESSING_STYLE = "informal"
ADDRESSING_STYLES = ("informal", "formal")
DEFAULT_BOT_SCOPE = "telegram"
BOT_SCOPES = ("telegram", "max")


class BotGeneralConfig(Base):
    """Settings that apply to onboarding throughout the whole bot."""

    __tablename__ = 'bot_general_config'
    id = Column(Integer, primary_key=True, default=1)
    profile_collect_name = Column(Boolean, default=True, nullable=False)
    profile_collect_gender = Column(Boolean, default=True, nullable=False)
    profile_collect_age = Column(Boolean, default=False, nullable=False)
    ai_processing_message_enabled = Column(Boolean, default=False, nullable=False)
    ai_processing_message_text = Column(
        Text,
        default=DEFAULT_AI_PROCESSING_MESSAGE_TEXT,
        nullable=False,
    )
    ai_processing_message_text_explicit = Column(Boolean, default=False, nullable=False)
    addressing_style = Column(String(16), default=DEFAULT_ADDRESSING_STYLE, nullable=False)
    telegram_default_language = Column(String(8), default="ru", nullable=False)
    telegram_language_selection_enabled = Column(Boolean, default=False, nullable=False)
    telegram_enabled_languages = Column(Text, default='["ru"]', nullable=False)
    multilingual_authoring_enabled = Column(Boolean, default=False, nullable=False)
    translations_revision = Column(Integer, default=0, nullable=False)
    reset_topic_on_start = Column(Boolean, default=False, nullable=False)


class BotAddressingConfig(Base):
    __tablename__ = 'bot_addressing_config'

    bot_scope = Column(String(32), primary_key=True)
    addressing_style = Column(String(16), default=DEFAULT_ADDRESSING_STYLE, nullable=False)


class BotSystemMessage(Base):
    __tablename__ = 'bot_system_messages'
    __table_args__ = (
        UniqueConstraint(
            'bot_scope',
            'translation_key',
            'locale',
            'addressing_style',
            name='uq_bot_system_message_scope_key_locale_style',
        ),
        Index('idx_bot_system_message_scope_key_locale', 'bot_scope', 'translation_key', 'locale'),
        CheckConstraint(
            "addressing_style IN ('informal', 'formal')",
            name='ck_bot_system_message_addressing_style',
        ),
    )

    id = Column(Integer, primary_key=True, autoincrement=True)
    bot_scope = Column(String(32), default=DEFAULT_BOT_SCOPE, nullable=False)
    translation_key = Column(String(255), nullable=False)
    locale = Column(String(8), nullable=False)
    addressing_style = Column(String(16), nullable=False)
    text = Column(Text, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)


class BotTranslation(Base):
    __tablename__ = 'bot_translations'
    __table_args__ = (
        UniqueConstraint('locale', 'translation_key', name='uq_bot_translation_locale_key'),
        Index('idx_bot_translation_locale', 'locale'),
    )

    id = Column(Integer, primary_key=True, autoincrement=True)
    locale = Column(String(8), nullable=False)
    translation_key = Column(String(255), nullable=False)
    text = Column(Text, nullable=False)
    source_hash = Column(String(64), nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)


class AdminContentPreference(Base):
    __tablename__ = 'admin_content_preferences'
    bot_id = Column(BigInteger, primary_key=True)
    admin_id = Column(BigInteger, primary_key=True)
    content_locale = Column(String(8), nullable=False, default='ru')


class ContentIdentityCounter(Base):
    __tablename__ = 'content_identity_counters'
    namespace = Column(String(255), primary_key=True)
    next_id = Column(Integer, nullable=False, default=0)


class UserMenuBinding(Base):
    __tablename__ = 'user_menu_bindings'
    user_id = Column(BigInteger, primary_key=True)
    label = Column(String(255), primary_key=True)
    resource_kind = Column(String(32), nullable=False)
    resource_id = Column(String(255), nullable=False)
    ambiguous = Column(Boolean, nullable=False, default=False)




class SecretTestQuestion(Base):
    __tablename__ = 'secret_test_questions'
    id = Column(Integer, primary_key=True, autoincrement=True)
    text = Column(Text, nullable=False)
    sort_order = Column(Integer, default=0)


class CaseStudy(Base):
    __tablename__ = 'case_studies'
    id = Column(Integer, primary_key=True, autoincrement=True)
    text = Column(Text, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)


class RandomMessage(Base):
    __tablename__ = 'random_messages'

    id = Column(Integer, primary_key=True, autoincrement=True)
    content = Column(Text, nullable=False)
    topic_id = Column(Integer, ForeignKey('topics.id'), nullable=True)

    category = Column(String, default="default")


async def get_all_admin_ids() -> set[int]:
    """OWNER_IDS из env + все is_admin=True из БД."""
    import os
    from sqlalchemy import select
    from config import OWNER_IDS
    raw_env_owners = os.environ.get('OWNER_IDS')
    if raw_env_owners is not None:
        try:
            owners = [int(x.strip()) for x in raw_env_owners.split(',') if x.strip()]
        except Exception:
            owners = OWNER_IDS
    else:
        owners = OWNER_IDS
    all_ids = set(owners)
    try:
        async with async_session_maker() as session:
            result = await session.execute(select(User.id).where(User.is_admin == True))
            all_ids.update({row[0] for row in result})
    except Exception:
        pass
    return all_ids


async def get_all_telegram_admin_ids() -> set[int]:
    """Все подтверждённые Telegram admin IDs (0 < id < 100_000_000_000, исключая MAX IDs)."""
    raw_ids = await get_all_admin_ids()
    return {uid for uid in raw_ids if isinstance(uid, int) and 0 < uid < 100_000_000_000}


def _migrate_deepseek_models(sync_conn) -> None:
    from sqlalchemy import text

    sync_conn.execute(text("""
        UPDATE ai_config
        SET deepseek_model = 'deepseek-v4-flash'
        WHERE deepseek_model IN ('deepseek-chat', 'deepseek-reasoner', 'deepseek-coder')
    """))
    sync_conn.execute(text("""
        UPDATE ai_config
        SET fallback_model = 'deepseek-v4-flash'
        WHERE fallback_provider = 'Deepseek'
          AND fallback_model IN ('deepseek-chat', 'deepseek-reasoner', 'deepseek-coder')
    """))


def _migrate_ai_config_models(sync_conn) -> None:
    """Safely and idempotently migrate retired/legacy models in ai_config to approved active models."""
    from sqlalchemy import text

    _migrate_deepseek_models(sync_conn)

    # 1. Migrate OpenAI chat and fallback models
    sync_conn.execute(text("""
        UPDATE ai_config
        SET openai_model = 'gpt-5.6-terra'
        WHERE openai_model IN ('gpt-4o', 'gpt-4o-mini', 'gpt-4-turbo', 'gpt-3.5-turbo', 'gpt-4.1')
    """))
    sync_conn.execute(text("""
        UPDATE ai_config
        SET fallback_model = 'gpt-5.6-terra'
        WHERE fallback_provider = 'OpenAI'
          AND fallback_model IN ('gpt-4o', 'gpt-4o-mini', 'gpt-4-turbo', 'gpt-3.5-turbo', 'gpt-4.1')
    """))

    # 2. Migrate Claude chat and fallback models (preserving model families)
    sync_conn.execute(text("""
        UPDATE ai_config
        SET claude_model = 'claude-opus-5'
        WHERE claude_model = 'claude-opus-4-1-20250805'
    """))
    sync_conn.execute(text("""
        UPDATE ai_config
        SET claude_model = 'claude-sonnet-5'
        WHERE claude_model = 'claude-sonnet-4-5-20250929'
    """))
    sync_conn.execute(text("""
        UPDATE ai_config
        SET claude_model = 'claude-haiku-4-5-20251001'
        WHERE claude_model = 'claude-3-haiku-20240307'
    """))

    sync_conn.execute(text("""
        UPDATE ai_config
        SET fallback_model = 'claude-opus-5'
        WHERE fallback_provider = 'Claude'
          AND fallback_model = 'claude-opus-4-1-20250805'
    """))
    sync_conn.execute(text("""
        UPDATE ai_config
        SET fallback_model = 'claude-sonnet-5'
        WHERE fallback_provider = 'Claude'
          AND fallback_model = 'claude-sonnet-4-5-20250929'
    """))
    sync_conn.execute(text("""
        UPDATE ai_config
        SET fallback_model = 'claude-haiku-4-5-20251001'
        WHERE fallback_provider = 'Claude'
          AND fallback_model = 'claude-3-haiku-20240307'
    """))

    # 3. Migrate Gemini chat and fallback models
    sync_conn.execute(text("""
        UPDATE ai_config
        SET gemini_model = 'gemini-3.7-flash'
        WHERE gemini_model IN ('gemini-2.0-flash', 'gemini-1.5-flash', 'gemini-1.5-pro', 'gemini-2.5-flash-preview-05-20', 'gemini-2.5-pro-preview-05-06')
    """))
    sync_conn.execute(text("""
        UPDATE ai_config
        SET fallback_model = 'gemini-3.7-flash'
        WHERE fallback_provider = 'Gemini'
          AND fallback_model IN ('gemini-2.0-flash', 'gemini-1.5-flash', 'gemini-1.5-pro', 'gemini-2.5-flash-preview-05-20', 'gemini-2.5-pro-preview-05-06')
    """))

    # 4. Migrate Vision models for active vision providers
    sync_conn.execute(text("""
        UPDATE ai_config
        SET vision_model = 'gemini-3.7-flash'
        WHERE vision_provider = 'Gemini'
          AND vision_model IN ('gemini-1.5-flash', 'gemini-1.5-pro', 'gemini-2.0-flash', 'gemini-3-flash-preview')
    """))
    sync_conn.execute(text("""
        UPDATE ai_config
        SET vision_model = 'claude-opus-5'
        WHERE vision_provider = 'Claude'
          AND vision_model = 'claude-opus-4-1-20250805'
    """))
    sync_conn.execute(text("""
        UPDATE ai_config
        SET vision_model = 'claude-sonnet-5'
        WHERE vision_provider = 'Claude'
          AND vision_model = 'claude-sonnet-4-5-20250929'
    """))
    sync_conn.execute(text("""
        UPDATE ai_config
        SET vision_model = 'claude-haiku-4-5-20251001'
        WHERE vision_provider = 'Claude'
          AND vision_model = 'claude-3-haiku-20240307'
    """))
    sync_conn.execute(text("""
        UPDATE ai_config
        SET vision_model = 'gpt-5.6-terra'
        WHERE vision_provider = 'OpenAI'
          AND vision_model IN ('gpt-4o', 'gpt-4o-mini')
    """))

    # 5. Migrate only retired direct Gemini image IDs. KIE image model IDs
    # remain untouched even when their model name contains a Google prefix.
    sync_conn.execute(text("""
        UPDATE ai_config
        SET image_generation_model = 'gemini-3.1-flash-image'
        WHERE LOWER(COALESCE(image_generation_provider, '')) = 'gemini'
          AND image_generation_model IN ('imagen-4.0-generate-001', 'gemini-3-pro-image-preview')
    """))
    sync_conn.execute(text("""
        UPDATE ai_config
        SET image_edit_model = 'gemini-3.1-flash-image'
        WHERE LOWER(COALESCE(image_edit_provider, '')) = 'gemini'
          AND image_edit_model IN ('imagen-4.0-generate-001', 'gemini-3-pro-image-preview')
    """))


async def _acquire_database_init_lock(conn):
    if getattr(getattr(conn, 'dialect', None), 'name', None) != 'postgresql':
        return
    await conn.execute(
        text("SELECT pg_advisory_xact_lock(:lock_key)"),
        {'lock_key': DATABASE_INIT_ADVISORY_LOCK_KEY},
    )


def _ensure_media_collection(sync_conn, name: str) -> int:
    collection_id = sync_conn.execute(
        text("SELECT id FROM media_collections WHERE name = :name"),
        {'name': name},
    ).scalar()
    if collection_id is not None:
        return int(collection_id)

    sync_conn.execute(
        text("INSERT INTO media_collections (name) VALUES (:name)"),
        {'name': name},
    )
    return int(sync_conn.execute(
        text("SELECT id FROM media_collections WHERE name = :name"),
        {'name': name},
    ).scalar())


def _ensure_topic_collection(sync_conn, topic_id: int, collection_id: int) -> None:
    exists = sync_conn.execute(
        text(
            "SELECT 1 FROM topic_media_collection "
            "WHERE topic_id = :topic_id AND collection_id = :collection_id"
        ),
        {'topic_id': topic_id, 'collection_id': collection_id},
    ).first()
    if exists is None:
        sync_conn.execute(
            text(
                "INSERT INTO topic_media_collection (topic_id, collection_id) "
                "VALUES (:topic_id, :collection_id)"
            ),
            {'topic_id': topic_id, 'collection_id': collection_id},
        )


def _ensure_collection_media(sync_conn, collection_id: int, media_id: int) -> None:
    exists = sync_conn.execute(
        text(
            "SELECT 1 FROM media_collection_items "
            "WHERE collection_id = :collection_id AND media_id = :media_id"
        ),
        {'collection_id': collection_id, 'media_id': media_id},
    ).first()
    if exists is None:
        sync_conn.execute(
            text(
                "INSERT INTO media_collection_items (collection_id, media_id) "
                "VALUES (:collection_id, :media_id)"
            ),
            {'collection_id': collection_id, 'media_id': media_id},
        )


def _migrate_legacy_media_ownership(sync_conn) -> None:
    collection_topics = {
        topic_id
        for (topic_id,) in sync_conn.execute(
            text(
                "SELECT DISTINCT tmc.topic_id "
                "FROM topic_media_collection tmc "
                "JOIN topics t ON t.id = tmc.topic_id "
                "JOIN media_collections mc ON mc.id = tmc.collection_id"
            )
        ).all()
    }
    direct_media = sync_conn.execute(
        text(
            "SELECT ml.id, ml.topic_id FROM media_library ml "
            "JOIN topics t ON t.id = ml.topic_id "
            "WHERE ml.topic_id IS NOT NULL ORDER BY ml.topic_id, ml.id"
        )
    ).all()
    topic_collections: dict[int, int] = {}
    for media_id, topic_id in direct_media:
        already_available = sync_conn.execute(
            text(
                "SELECT 1 FROM topic_media_collection tc "
                "JOIN media_collection_items ci ON ci.collection_id = tc.collection_id "
                "WHERE tc.topic_id = :topic_id AND ci.media_id = :media_id"
            ),
            {'topic_id': topic_id, 'media_id': media_id},
        ).first()
        if already_available is not None:
            continue
        collection_id = topic_collections.get(topic_id)
        if collection_id is None:
            collection_id = _ensure_media_collection(sync_conn, f"__legacy_topic_{topic_id}")
            topic_collections[topic_id] = collection_id
            _ensure_topic_collection(sync_conn, topic_id, collection_id)
        _ensure_collection_media(sync_conn, collection_id, media_id)

    legacy_decks = sync_conn.execute(
        text(
            "SELECT d.topic_id, d.deck_name FROM topic_media_deck d "
            "JOIN topics t ON t.id = d.topic_id "
            "ORDER BY d.topic_id, d.deck_name"
        )
    ).all()
    for topic_id, deck_name in legacy_decks:
        if topic_id in collection_topics:
            continue
        media_ids = sync_conn.execute(
            text(
                "SELECT id FROM media_library "
                "WHERE category = :deck_name ORDER BY id"
            ),
            {'deck_name': deck_name},
        ).all()
        if not media_ids:
            continue
        digest = hashlib.sha256(str(deck_name).encode('utf-8')).hexdigest()[:12]
        collection_id = _ensure_media_collection(
            sync_conn,
            f"__legacy_deck_{topic_id}_{digest}",
        )
        _ensure_topic_collection(sync_conn, topic_id, collection_id)
        for (media_id,) in media_ids:
            _ensure_collection_media(sync_conn, collection_id, media_id)

    sync_conn.execute(text("UPDATE media_library SET topic_id = NULL WHERE topic_id IS NOT NULL"))
    sync_conn.execute(text("DELETE FROM topic_media_deck"))


def verify_yookassa_recurring_safety_schema(sync_conn) -> None:
    """
    Production startup and test safety verifier for YooKassa recurring charging.
    Asserts presence and correct definition of:
    1. user_subscriptions.retry_not_before column
    2. yookassa_recurring_attempts.request_payload column
    3. idx_unresolved_yookassa_attempt partial unique index with status IN ('claimed', 'pending', 'unknown')
    """
    from sqlalchemy import text, inspect as sa_inspect
    insp = sa_inspect(sync_conn)

    sub_columns = [c['name'] for c in insp.get_columns('user_subscriptions')]
    if 'retry_not_before' not in sub_columns:
        raise RuntimeError("Critical column user_subscriptions.retry_not_before is missing")

    yk_attempt_cols = [c['name'] for c in insp.get_columns('yookassa_recurring_attempts')]
    if 'request_payload' not in yk_attempt_cols:
        raise RuntimeError("Critical column yookassa_recurring_attempts.request_payload is missing")

    dialect_name = sync_conn.dialect.name
    if dialect_name == "sqlite":
        row = sync_conn.execute(text(
            "SELECT sql FROM sqlite_master WHERE type = 'index' AND name = 'idx_unresolved_yookassa_attempt'"
        )).first()
        if not row or not row[0]:
            raise RuntimeError("Critical index idx_unresolved_yookassa_attempt is missing in SQLite")
        sql_def = row[0]
    elif dialect_name == "postgresql":
        from payment_index_validation import read_postgres_unresolved_index, validate_postgres_unresolved_index
        validate_postgres_unresolved_index(read_postgres_unresolved_index(sync_conn))
        return
    else:
        indexes = insp.get_indexes('yookassa_recurring_attempts')
        idx_info = next((i for i in indexes if i['name'] == 'idx_unresolved_yookassa_attempt'), None)
        if not idx_info or not idx_info.get('unique') or 'subscription_id' not in idx_info.get('column_names', []):
            raise RuntimeError("Critical index idx_unresolved_yookassa_attempt verification failed")
        return

    import re
    # 1. Structural check: Must be UNIQUE index
    if not re.search(r'\bCREATE\s+UNIQUE\s+INDEX\b', sql_def, re.IGNORECASE):
        raise RuntimeError("Critical index idx_unresolved_yookassa_attempt is not UNIQUE")

    # 2. Structural check: Must index exactly subscription_id before WHERE
    col_match = re.search(r'\(\s*["`]?subscription_id["`]?\s*\)\s+WHERE\b', sql_def, re.IGNORECASE)
    if not col_match:
        raise RuntimeError("Critical index idx_unresolved_yookassa_attempt does not index subscription_id")

    # 3. Structural check: Predicate after WHERE
    where_match = re.search(r'\bWHERE\b', sql_def, re.IGNORECASE)
    if not where_match:
        raise RuntimeError("Critical index idx_unresolved_yookassa_attempt missing WHERE clause")
    where_clause = sql_def[where_match.end():].strip()

    def _strip_outer_parens(s: str) -> str:
        s = s.strip()
        while s.startswith("(") and s.endswith(")"):
            depth = 0
            matched = False
            for i, ch in enumerate(s):
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                    if depth == 0:
                        matched = (i == len(s) - 1)
                        break
            if matched:
                s = s[1:-1].strip()
            else:
                break
        return s

    pred = _strip_outer_parens(where_clause)

    # Reject additional connectors, boolean logic, or negation anywhere in predicate
    if re.search(r'\b(AND|OR|NOT)\b', pred, re.IGNORECASE) or "!=" in pred or "<>" in pred:
        raise RuntimeError("Critical index idx_unresolved_yookassa_attempt contains disallowed operator or connector")

    # Match exact predicate structure:
    # 1. IN form: status IN ('claimed', 'pending', 'unknown')
    # 2. ANY form: (status)::text = ANY (ARRAY['claimed'::varchar, ...]::text[])
    in_pattern = r'^\(*["`]?status["`]?\)*(?:::[a-zA-Z0-9_\s]+)?\s+IN\s*\((.+)\)$'
    any_pattern = r'^\(*["`]?status["`]?\)*(?:::[a-zA-Z0-9_\s]+)?\s*=\s*ANY\s*\(\s*\(?\s*ARRAY\s*\[(.+?)\]\s*\)?(?:::text\[\]|::varchar\[\]|::character\s+varying\[\]|::[a-zA-Z0-9_\s\[\]]+)?\s*\)$'

    match_in = re.match(in_pattern, pred, re.IGNORECASE)
    match_any = re.match(any_pattern, pred, re.IGNORECASE)

    if match_in:
        items_raw = match_in.group(1)
    elif match_any:
        items_raw = match_any.group(1)
    else:
        raise RuntimeError(
            f"Critical index idx_unresolved_yookassa_attempt predicate is not recognized: '{pred}'"
        )

    # Validate each item in the list
    items = [item.strip() for item in items_raw.split(',')]
    extracted_states = set()
    for item in items:
        item_match = re.match(r"^'([a-zA-Z0-9_]+)'(?:::text|::varchar|::character\s+varying)?$", item.strip(), re.IGNORECASE)
        if not item_match:
            raise RuntimeError(f"Critical index idx_unresolved_yookassa_attempt contains invalid state item: '{item}'")
        extracted_states.add(item_match.group(1).lower())

    expected_states = {"claimed", "pending", "unknown"}
    if extracted_states != expected_states:
        raise RuntimeError(
            f"Critical index idx_unresolved_yookassa_attempt predicate has invalid states: {extracted_states}, "
            f"expected exactly {expected_states}"
        )


def verify_payment_notification_outbox_schema(sync_conn) -> None:
    """
    Fail-closed structural safety verifier for payment notification outbox.
    Asserts presence and correct definition of:
    1. Table payment_notification_outbox
    2. All required columns
    3. Unique index/constraint on unique_key
    4. Composite worker index on (status, next_retry_at)
    5. Composite lease index on (status, lease_until)
    """
    from sqlalchemy import inspect as sa_inspect
    insp = sa_inspect(sync_conn)

    if not insp.has_table("payment_notification_outbox"):
        raise RuntimeError("Critical table payment_notification_outbox is missing")

    required_cols = {
        "id", "unique_key", "provider", "payment_id", "attempt_id", "recipient_id",
        "event_type", "event_payload_json", "status", "claim_token", "lease_until",
        "attempts", "max_attempts", "next_retry_at", "last_error", "delivered_at",
        "created_at", "updated_at"
    }
    cols = {c["name"] for c in insp.get_columns("payment_notification_outbox")}
    missing_cols = required_cols - cols
    if missing_cols:
        raise RuntimeError(f"Critical columns missing in payment_notification_outbox: {missing_cols}")

    indexes = insp.get_indexes("payment_notification_outbox")
    u_constraints = insp.get_unique_constraints("payment_notification_outbox")

    has_unique_key = any(idx.get("unique") and idx.get("column_names") == ["unique_key"] for idx in indexes)
    if not has_unique_key:
        has_unique_key = any(uc.get("column_names") == ["unique_key"] for uc in u_constraints)
    if not has_unique_key:
        raise RuntimeError("Critical unique index on payment_notification_outbox.unique_key is missing")

    has_worker_scan = any(idx.get("column_names") == ["status", "next_retry_at"] for idx in indexes)
    if not has_worker_scan:
        raise RuntimeError("Critical composite index on payment_notification_outbox(status, next_retry_at) is missing")

    has_lease_rec = any(idx.get("column_names") == ["status", "lease_until"] for idx in indexes)
    if not has_lease_rec:
        raise RuntimeError("Critical composite index on payment_notification_outbox(status, lease_until) is missing")


def verify_event_reminder_chains_schema(sync_conn) -> None:
    """
    Fail-closed structural safety verifier for event reminder chains subsystem (Revision 11).
    Asserts presence and correct definition of:
    1. Tables deep_link_namespace, event_scenarios, event_steps, event_registrations,
       event_deliveries, event_delivery_resolutions.
    2. Required columns and NOT NULL nullability constraints on all tables.
    3. Critical foreign keys and ondelete='RESTRICT' actions.
    4. Model CheckConstraints.
    5. Critical unique constraints and composite indexes with strict column order.
    """
    from sqlalchemy import inspect as sa_inspect
    insp = sa_inspect(sync_conn)

    # 1. Table presence
    required_tables = [
        "deep_link_namespace",
        "event_scenarios",
        "event_steps",
        "event_registrations",
        "event_deliveries",
        "event_delivery_resolutions",
    ]
    new_schema_available = (
        insp.has_table("event_scenario_media")
        and insp.has_table("event_delivery_parts")
        and any(column.get("name") == "file_id" for column in insp.get_columns("event_scenario_media"))
        and any(column.get("name") == "payload_json" for column in insp.get_columns("event_delivery_parts"))
    )
    if new_schema_available:
        required_tables.extend(("event_scenario_media", "event_delivery_parts"))
    for tbl in required_tables:
        if not insp.has_table(tbl):
            raise RuntimeError(f"Critical table {tbl} is missing")

    # 2. Column presence and NOT NULL nullability
    table_column_specs = {
        "deep_link_namespace": {
            "required_not_null": {"code", "kind", "created_at"},
            "optional_nullable": {"reference_id"},
        },
        "event_scenarios": {
            "required_not_null": {
                "id", "code", "event_type", "title", "starts_at", "duration_minutes",
                "is_active", "is_archived", "schedule_revision", "content_version", "media_order", "media_mode",
                "created_at", "updated_at",
            },
            "optional_nullable": {"place", "link", "archived_at", "description"},
        },
        "event_steps": {
            "required_not_null": {
                "id", "event_id", "offset_minutes", "message_text", "step_version",
                "sort_order", "is_archived", "include_event_details", "created_at", "updated_at",
            },
            "optional_nullable": set(),
        },
        "event_registrations": {
            "required_not_null": {
                "id", "event_id", "user_id", "status", "generation",
                "registration_mode", "registered_at", "updated_at",
            },
            "optional_nullable": {"cancelled_at", "rejoined_at"},
        },
        "event_deliveries": {
            "required_not_null": {
                "id", "event_id", "user_id", "registration_id", "retry_index",
                "message_kind", "delivery_key", "due_at", "next_attempt_at",
                "schedule_revision", "registration_generation", "platform",
                "status", "attempt_count", "content_version_snapshot", "created_at", "updated_at",
            },
            "optional_nullable": {
                "step_id", "parent_delivery_id", "expires_at", "skip_reason",
                "claim_token", "claimed_at", "lease_until", "send_started_at",
                "sent_at", "finished_at", "last_error", "external_message_id",
                "rendered_text_snapshot", "template_text_snapshot",
            },
        },
        "event_delivery_resolutions": {
            "required_not_null": {
                "id", "delivery_id", "admin_id", "resolution_type",
                "resolution_reason", "resolved_at",
            },
            "optional_nullable": set(),
        },
        "event_scenario_media": {
            "required_not_null": {"id", "event_id", "file_type", "file_id", "sort_order", "created_at", "updated_at"},
            "optional_nullable": {"max_token", "source_platform", "source_file_id"},
        },
        "event_delivery_parts": {
            "required_not_null": {
                "id", "delivery_id", "part_index", "part_kind", "payload_json", "content_version",
                "status", "attempt_count", "next_attempt_at", "created_at", "updated_at",
            },
            "optional_nullable": {
                "claim_token", "lease_until", "send_started_at", "sent_at", "finished_at",
                "external_message_id", "last_error",
            },
        },
    }

    if not new_schema_available:
        table_column_specs["event_scenarios"]["required_not_null"].discard("media_order")
        table_column_specs["event_scenarios"]["required_not_null"].discard("media_mode")
        table_column_specs["event_scenarios"]["optional_nullable"].discard("description")
        table_column_specs["event_steps"]["required_not_null"].discard("include_event_details")
        table_column_specs["event_deliveries"]["required_not_null"].discard("content_version_snapshot")
        table_column_specs.pop("event_scenario_media", None)
        table_column_specs.pop("event_delivery_parts", None)

    for tbl, specs in table_column_specs.items():
        cols = {c["name"]: c for c in insp.get_columns(tbl)}
        all_expected = specs["required_not_null"] | specs["optional_nullable"]
        for col_name in all_expected:
            if col_name not in cols:
                raise RuntimeError(f"Critical column {col_name} missing in {tbl}")
        for col_name in specs["required_not_null"]:
            if cols[col_name].get("nullable") is not False:
                raise RuntimeError(f"Critical column {col_name} in {tbl} must be NOT NULL")

    # A VARCHAR(255) leftover in PostgreSQL would reject a valid 1000-character title.
    if sync_conn.dialect.name == "postgresql":
        title_column = next(
            col for col in insp.get_columns("event_scenarios") if col["name"] == "title"
        )
        current_length = getattr(title_column["type"], "length", None)
        if current_length is not None and current_length < EVENT_TITLE_MAX_LENGTH:
            raise RuntimeError(
                f"event_scenarios.title allows only {current_length} characters; "
                f"expected at least {EVENT_TITLE_MAX_LENGTH}"
            )

    # 3. Foreign Keys and ondelete actions (RESTRICT)
    expected_foreign_keys = {
        "event_steps": [
            {
                "constrained_columns": ["event_id"],
                "referred_table": "event_scenarios",
                "referred_columns": ["id"],
                "ondelete": "RESTRICT",
            },
        ],
        "event_registrations": [
            {
                "constrained_columns": ["event_id"],
                "referred_table": "event_scenarios",
                "referred_columns": ["id"],
                "ondelete": "RESTRICT",
            },
            {
                "constrained_columns": ["user_id"],
                "referred_table": "users",
                "referred_columns": ["id"],
                "ondelete": "RESTRICT",
            },
        ],
        "event_deliveries": [
            {
                "constrained_columns": ["event_id"],
                "referred_table": "event_scenarios",
                "referred_columns": ["id"],
                "ondelete": "RESTRICT",
            },
            {
                "constrained_columns": ["user_id"],
                "referred_table": "users",
                "referred_columns": ["id"],
                "ondelete": "RESTRICT",
            },
            {
                "constrained_columns": ["registration_id"],
                "referred_table": "event_registrations",
                "referred_columns": ["id"],
                "ondelete": "RESTRICT",
            },
            {
                "constrained_columns": ["step_id"],
                "referred_table": "event_steps",
                "referred_columns": ["id"],
                "ondelete": "RESTRICT",
            },
            {
                "constrained_columns": ["parent_delivery_id"],
                "referred_table": "event_deliveries",
                "referred_columns": ["id"],
                "ondelete": "RESTRICT",
            },
        ],
        "event_delivery_resolutions": [
            {
                "constrained_columns": ["delivery_id"],
                "referred_table": "event_deliveries",
                "referred_columns": ["id"],
                "ondelete": "RESTRICT",
            },
        ],
        "event_scenario_media": [
            {
                "constrained_columns": ["event_id"],
                "referred_table": "event_scenarios",
                "referred_columns": ["id"],
                "ondelete": "RESTRICT",
            },
        ],
        "event_delivery_parts": [
            {
                "constrained_columns": ["delivery_id"],
                "referred_table": "event_deliveries",
                "referred_columns": ["id"],
                "ondelete": "RESTRICT",
            },
        ],
    }
    if not new_schema_available:
        expected_foreign_keys.pop("event_scenario_media", None)
        expected_foreign_keys.pop("event_delivery_parts", None)

    for tbl, fks_expected in expected_foreign_keys.items():
        actual_fks = insp.get_foreign_keys(tbl)
        for exp in fks_expected:
            exp_cols = exp["constrained_columns"]
            exp_ref_tbl = exp["referred_table"]
            exp_ref_cols = exp["referred_columns"]
            exp_ondelete = exp["ondelete"].upper()

            matched = False
            for act in actual_fks:
                act_cols = act.get("constrained_columns") or []
                act_ref_tbl = act.get("referred_table")
                act_ref_cols = act.get("referred_columns") or []
                act_ondelete = str((act.get("options") or {}).get("ondelete") or "").upper()

                if act_cols == exp_cols and act_ref_tbl == exp_ref_tbl and act_ref_cols == exp_ref_cols:
                    if act_ondelete != exp_ondelete:
                        raise RuntimeError(
                            f"ForeignKey {tbl}.{exp_cols} -> {exp_ref_tbl} has ondelete='{act_ondelete}', expected '{exp_ondelete}'"
                        )
                    matched = True
                    break
            if not matched:
                raise RuntimeError(
                    f"Critical foreign key missing: {tbl}.{exp_cols} -> {exp_ref_tbl}.{exp_ref_cols}"
                )

    # 4. Check Constraints
    expected_check_constraints = {
        "deep_link_namespace": {
            "ck_deep_link_namespace_kind",
        },
        "event_scenarios": {
            "ck_event_scenarios_type",
            "ck_event_scenarios_duration",
            "ck_event_scenarios_revision",
            "ck_event_scenarios_content_version",
            "ck_event_scenarios_location",
            "ck_event_scenarios_media_order",
            "ck_event_scenarios_media_mode",
        },
        "event_steps": {
            "ck_event_steps_step_version",
        },
        "event_registrations": {
            "ck_event_registrations_status",
            "ck_event_registrations_mode",
            "ck_event_registrations_generation",
        },
        "event_deliveries": {
            "ck_event_deliveries_kind",
            "ck_event_deliveries_status",
            "ck_event_deliveries_step_kind",
            "ck_event_deliveries_platform",
            "ck_event_deliveries_retry_index",
            "ck_event_deliveries_reg_gen",
            "ck_event_deliveries_attempt_count",
            "ck_event_deliveries_content_version",
        },
        "event_delivery_resolutions": {
            "ck_event_delivery_resolution_type",
        },
        "event_scenario_media": {
            "ck_event_scenario_media_type",
            "ck_event_scenario_media_order",
        },
        "event_delivery_parts": {
            "ck_event_delivery_part_kind",
            "ck_event_delivery_part_status",
            "ck_event_delivery_part_order",
            "ck_event_delivery_part_attempt_count",
        },
    }
    if not new_schema_available:
        expected_check_constraints["event_scenarios"].discard("ck_event_scenarios_media_order")
        expected_check_constraints["event_scenarios"].discard("ck_event_scenarios_media_mode")
        expected_check_constraints["event_deliveries"].discard("ck_event_deliveries_content_version")
        expected_check_constraints.pop("event_scenario_media", None)
        expected_check_constraints.pop("event_delivery_parts", None)

    for tbl, expected_cks in expected_check_constraints.items():
        actual_ck_names = {ck.get("name") for ck in insp.get_check_constraints(tbl)}
        for ck_name in expected_cks:
            if ck_name not in actual_ck_names:
                raise RuntimeError(f"Critical check constraint {ck_name} missing on {tbl}")

    # 5. Composite indexes (strict order, no set()) and unique constraints
    def _has_ordered_index(table_name: str, expected_cols: list[str], unique: bool | None = None) -> bool:
        for idx in insp.get_indexes(table_name):
            col_names = idx.get("column_names") or []
            if col_names == expected_cols:
                if unique is None or bool(idx.get("unique")) == unique:
                    return True
        return False

    def _has_ordered_unique(table_name: str, expected_cols: list[str]) -> bool:
        pk = insp.get_pk_constraint(table_name)
        if pk and (pk.get("constrained_columns") or []) == expected_cols:
            return True
        for uc in insp.get_unique_constraints(table_name):
            if (uc.get("column_names") or []) == expected_cols:
                return True
        for idx in insp.get_indexes(table_name):
            if bool(idx.get("unique")) and (idx.get("column_names") or []) == expected_cols:
                return True
        return False

    if not _has_ordered_unique("deep_link_namespace", ["code"]):
        raise RuntimeError("Critical unique constraint or PK on deep_link_namespace.code is missing")

    if not _has_ordered_unique("event_scenarios", ["code"]):
        raise RuntimeError("Critical unique constraint on event_scenarios.code is missing")

    if not _has_ordered_unique("event_registrations", ["event_id", "user_id"]):
        raise RuntimeError("Critical unique constraint uq_event_registrations_event_user is missing")

    if not _has_ordered_unique("event_deliveries", ["delivery_key"]):
        raise RuntimeError("Critical unique constraint on event_deliveries.delivery_key is missing")

    if not _has_ordered_unique("event_deliveries", ["registration_id", "step_id", "retry_index"]):
        raise RuntimeError("Critical unique constraint uq_event_delivery_scheduled is missing")

    if not _has_ordered_index("event_deliveries", ["parent_delivery_id"], unique=True):
        raise RuntimeError("Critical unique index uq_event_deliveries_parent_delivery_id is missing")

    # Strict column order check for composite poll index
    if not _has_ordered_index("event_deliveries", ["status", "next_attempt_at", "due_at"], unique=False):
        raise RuntimeError(
            "Critical index ix_event_deliveries_poll with ordered columns (status, next_attempt_at, due_at) is missing"
        )

    # Strict column order check for composite execution order index
    if not _has_ordered_index("event_steps", ["event_id", "offset_minutes", "sort_order", "id"], unique=False):
        raise RuntimeError(
            "Critical index ix_event_steps_execution_order with ordered columns (event_id, offset_minutes, sort_order, id) is missing"
        )

    if new_schema_available:
        if not _has_ordered_unique("event_scenario_media", ["event_id", "sort_order"]):
            raise RuntimeError("Critical unique constraint uq_event_scenario_media_order is missing")
        if not _has_ordered_unique("event_delivery_parts", ["delivery_id", "part_index"]):
            raise RuntimeError("Critical unique constraint uq_event_delivery_part_index is missing")
        if not _has_ordered_index("event_delivery_parts", ["status", "next_attempt_at"], unique=False):
            raise RuntimeError("Critical index ix_event_delivery_parts_poll is missing")




def _migrate_media_edit_sources(sync_conn):
    from sqlalchemy import inspect

    media_columns = {column['name'] for column in inspect(sync_conn).get_columns('media_library')}
    for column in ('source_platform', 'source_url'):
        if column not in media_columns:
            sync_conn.execute(text(f"ALTER TABLE media_library ADD COLUMN {column} VARCHAR"))
    if 'source_image_bytes' not in media_columns:
        binary_type = 'BYTEA' if sync_conn.dialect.name == 'postgresql' else 'BLOB'
        sync_conn.execute(text(f"ALTER TABLE media_library ADD COLUMN source_image_bytes {binary_type}"))


def _migrate_media_templates(sync_conn):
    from sqlalchemy import inspect

    columns = {column['name'] for column in inspect(sync_conn).get_columns('media_library')}
    if 'render_template_enabled' not in columns:
        sync_conn.execute(text('ALTER TABLE media_library ADD COLUMN render_template_enabled BOOLEAN NOT NULL DEFAULT FALSE'))
    if 'render_template_config' not in columns:
        sync_conn.execute(text('ALTER TABLE media_library ADD COLUMN render_template_config JSON'))


def _migrate_certificate_followup(sync_conn):
    from sqlalchemy import inspect
    CertificateFollowupConfig.__table__.create(sync_conn, checkfirst=True)
    CertificateIssuanceReceipt.__table__.create(sync_conn, checkfirst=True)
    inspector = inspect(sync_conn)
    if inspector.has_table('certificate_issuance_receipts'):
        ts_type = 'TIMESTAMP' if getattr(sync_conn.dialect, 'name', '') == 'postgresql' else 'DATETIME'
        cols = {column['name'] for column in inspector.get_columns('certificate_issuance_receipts')}
        additive_columns = (
            ('config_id', 'INTEGER'),
            ('deferred_data_json', 'TEXT'),
            ('selected_button_id', 'VARCHAR(64)'),
            ('selected_at', ts_type),
            ('chat_id', 'BIGINT'),
            ('issued_snapshot_json', 'TEXT'),
            ('event_status', 'VARCHAR(32)'),
            ('event_message_id', 'INTEGER'),
            ('event_recorded_at', ts_type),
            ('continuation_status', 'VARCHAR(32)'),
            ('continuation_message_id', 'VARCHAR(64)'),
            ('continuation_attempts', 'INTEGER NOT NULL DEFAULT 0'),
            ('continuation_error', 'TEXT'),
            ('claim_token', 'VARCHAR(64)'),
            ('lease_until', ts_type),
            ('send_started_at', ts_type),
            ('updated_at', ts_type),
        )
        added_updated_at = 'updated_at' not in cols
        for col_name, col_type in additive_columns:
            if col_name not in cols:
                sync_conn.execute(text(f'ALTER TABLE certificate_issuance_receipts ADD COLUMN {col_name} {col_type}'))
        if added_updated_at:
            sync_conn.execute(
                text(
                    'UPDATE certificate_issuance_receipts '
                    'SET updated_at = COALESCE(completed_at, created_at) '
                    'WHERE updated_at IS NULL'
                )
            )
        sync_conn.execute(
            text(
                'CREATE INDEX IF NOT EXISTS idx_cert_receipt_lease '
                'ON certificate_issuance_receipts (status, lease_until)'
            )
        )


def _migrate_pending_topic_navigations(sync_conn):
    from sqlalchemy import inspect

    PendingTopicNavigation.__table__.create(sync_conn, checkfirst=True)
    existing_cols = {c['name'] for c in inspect(sync_conn).get_columns('pending_topic_navigations')}
    if 'gate_prompt_send_started_at' not in existing_cols:
        sync_conn.execute(
            text('ALTER TABLE pending_topic_navigations ADD COLUMN gate_prompt_send_started_at TIMESTAMP')
        )
    sync_conn.execute(
        text(
            'CREATE INDEX IF NOT EXISTS idx_pending_topic_nav_user_status '
            'ON pending_topic_navigations (user_id, status)'
        )
    )
    sync_conn.execute(
        text(
            'CREATE INDEX IF NOT EXISTS idx_pending_topic_nav_platform_lease '
            'ON pending_topic_navigations (platform, status, lease_until)'
        )
    )


def _migrate_bot_system_messages(sync_conn):
    from sqlalchemy import inspect

    table_name = 'bot_system_messages'
    inspector = inspect(sync_conn)
    if not inspector.has_table(table_name):
        return False
    columns = {column['name'] for column in inspector.get_columns(table_name)}
    legacy_migrated = False
    if 'bot_scope' not in columns:
        legacy_migrated = True
        if sync_conn.dialect.name == 'sqlite':
            sync_conn.execute(text('ALTER TABLE bot_system_messages RENAME TO bot_system_messages_legacy'))
            sync_conn.execute(text(
                "CREATE TABLE bot_system_messages ("
                "id INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT, "
                "bot_scope VARCHAR(32) DEFAULT 'telegram' NOT NULL, "
                "translation_key VARCHAR(255) NOT NULL, "
                "locale VARCHAR(8) NOT NULL, "
                "addressing_style VARCHAR(16) NOT NULL, "
                "text TEXT NOT NULL, "
                "updated_at DATETIME NOT NULL, "
                "CONSTRAINT uq_bot_system_message_scope_key_locale_style "
                "UNIQUE (bot_scope, translation_key, locale, addressing_style), "
                "CONSTRAINT ck_bot_system_message_addressing_style "
                "CHECK (addressing_style IN ('informal', 'formal'))"
                ")"
            ))
            sync_conn.execute(text(
                "INSERT INTO bot_system_messages "
                "(id, bot_scope, translation_key, locale, addressing_style, text, updated_at) "
                "SELECT id, 'telegram', translation_key, locale, addressing_style, text, updated_at "
                "FROM bot_system_messages_legacy"
            ))
            sync_conn.execute(text('DROP TABLE bot_system_messages_legacy'))
        else:
            sync_conn.execute(text(
                "ALTER TABLE bot_system_messages "
                "ADD COLUMN bot_scope VARCHAR(32) DEFAULT 'telegram' NOT NULL"
            ))
            if sync_conn.dialect.name == 'postgresql':
                sync_conn.execute(text(
                    "ALTER TABLE bot_system_messages "
                    "DROP CONSTRAINT IF EXISTS uq_bot_system_message_key_locale_style"
                ))
                sync_conn.execute(text(
                    "ALTER TABLE bot_system_messages "
                    "ADD CONSTRAINT uq_bot_system_message_scope_key_locale_style "
                    "UNIQUE (bot_scope, translation_key, locale, addressing_style)"
                ))
    sync_conn.execute(text(
        "CREATE INDEX IF NOT EXISTS idx_bot_system_message_scope_key_locale "
        "ON bot_system_messages (bot_scope, translation_key, locale)"
    ))
    return legacy_migrated


async def init_db():
    async with engine.begin() as conn:
        await _acquire_database_init_lock(conn)
        await conn.run_sync(Base.metadata.create_all)

        from sqlalchemy import text, inspect as sa_inspect

        def _check_and_migrate(sync_conn):
            insp = sa_inspect(sync_conn)
            dialect_name = getattr(sync_conn.dialect, "name", "")
            _migrate_media_edit_sources(sync_conn)
            _migrate_media_templates(sync_conn)
            _migrate_certificate_followup(sync_conn)
            _migrate_pending_topic_navigations(sync_conn)
            legacy_system_messages_migrated = _migrate_bot_system_messages(sync_conn)
            sync_conn.execute(text(
                "UPDATE media_library SET media_type = 'photo' "
                "WHERE LOWER(media_type) = 'image'"
            ))
            _migrate_legacy_media_ownership(sync_conn)
            user_columns = [c['name'] for c in insp.get_columns('users')]
            if 'response_length' not in user_columns:
                sync_conn.execute(text("ALTER TABLE users ADD COLUMN response_length VARCHAR DEFAULT 'normal' NOT NULL"))
            if 'birth_day' not in user_columns:
                sync_conn.execute(text("ALTER TABLE users ADD COLUMN birth_day INTEGER"))
            if 'birth_month' not in user_columns:
                sync_conn.execute(text("ALTER TABLE users ADD COLUMN birth_month INTEGER"))
            if 'birth_year' not in user_columns:
                sync_conn.execute(text("ALTER TABLE users ADD COLUMN birth_year INTEGER"))
            if 'can_view_history' not in user_columns:
                sync_conn.execute(text("ALTER TABLE users ADD COLUMN can_view_history BOOLEAN DEFAULT FALSE NOT NULL"))
            if 'accepted_disclaimer' not in user_columns:
                sync_conn.execute(text("ALTER TABLE users ADD COLUMN accepted_disclaimer BOOLEAN DEFAULT FALSE NOT NULL"))
            if 'current_topic_id' not in user_columns:
                sync_conn.execute(text("ALTER TABLE users ADD COLUMN current_topic_id INTEGER REFERENCES topics(id)"))
            if 'referred_by' not in user_columns:
                sync_conn.execute(text("ALTER TABLE users ADD COLUMN referred_by BIGINT"))
            if 'tg_user_id' not in user_columns:
                sync_conn.execute(text("ALTER TABLE users ADD COLUMN tg_user_id BIGINT"))
            if 'metadata_json' not in user_columns:
                sync_conn.execute(text("ALTER TABLE users ADD COLUMN metadata_json TEXT DEFAULT '{}' NOT NULL"))
            if 'ai_debug_enabled' not in user_columns:
                sync_conn.execute(text("ALTER TABLE users ADD COLUMN ai_debug_enabled BOOLEAN DEFAULT FALSE NOT NULL"))
            if 'telegram_language_code' not in user_columns:
                sync_conn.execute(text("ALTER TABLE users ADD COLUMN telegram_language_code VARCHAR(8)"))

            followup_columns = [c['name'] for c in insp.get_columns('followup_campaigns')]
            if 'stage_mode' not in followup_columns:
                sync_conn.execute(text(
                    "ALTER TABLE followup_campaigns ADD COLUMN stage_mode VARCHAR DEFAULT 'all' NOT NULL"
                ))
            if 'stage_values' not in followup_columns:
                sync_conn.execute(text(
                    "ALTER TABLE followup_campaigns ADD COLUMN stage_values TEXT DEFAULT '' NOT NULL"
                ))
            if 'stage_include_unset' not in followup_columns:
                sync_conn.execute(text(
                    "ALTER TABLE followup_campaigns ADD COLUMN stage_include_unset BOOLEAN DEFAULT FALSE NOT NULL"
                ))
            if 'metadata_field_path' not in followup_columns:
                sync_conn.execute(text("ALTER TABLE followup_campaigns ADD COLUMN metadata_field_path VARCHAR"))
            if 'metadata_operator' not in followup_columns:
                sync_conn.execute(text("ALTER TABLE followup_campaigns ADD COLUMN metadata_operator VARCHAR"))
            if 'metadata_expected_value' not in followup_columns:
                sync_conn.execute(text("ALTER TABLE followup_campaigns ADD COLUMN metadata_expected_value TEXT"))
            if 'stop_events' not in followup_columns:
                sync_conn.execute(text(
                    "ALTER TABLE followup_campaigns ADD COLUMN stop_events TEXT DEFAULT '' NOT NULL"
                ))
            sync_conn.execute(text(
                "UPDATE followup_campaigns SET stage_mode = 'all' "
                "WHERE stage_mode IS NULL OR stage_mode = ''"
            ))
            sync_conn.execute(text(
                "UPDATE followup_campaigns SET stage_values = '' WHERE stage_values IS NULL"
            ))
            sync_conn.execute(text(
                "UPDATE followup_campaigns SET stage_include_unset = FALSE "
                "WHERE stage_include_unset IS NULL"
            ))
            sync_conn.execute(text(
                "UPDATE followup_campaigns SET stage_mode = 'all_legacy' "
                "WHERE LOWER(TRIM(COALESCE(stage_mode, ''))) IN ('all', 'all_stages') "
                "AND COALESCE(stage_include_unset, FALSE) = FALSE"
            ))
            sync_conn.execute(text(
                "UPDATE followup_campaigns SET stage_mode = 'all_except_legacy' "
                "WHERE LOWER(TRIM(COALESCE(stage_mode, ''))) = 'all_except' "
                "AND COALESCE(stage_include_unset, FALSE) = FALSE "
                "AND COALESCE(stage_values, '') NOT LIKE '%[не задан]%'"
            ))
            sync_conn.execute(text(
                "UPDATE followup_campaigns SET stop_events = '' WHERE stop_events IS NULL"
            ))

            attempt_columns = [c['name'] for c in insp.get_columns('followup_delivery_attempts')]
            if 'attempt_count' not in attempt_columns:
                sync_conn.execute(text(
                    "ALTER TABLE followup_delivery_attempts "
                    "ADD COLUMN attempt_count INTEGER DEFAULT 1 NOT NULL"
                ))
            sync_conn.execute(text(
                "UPDATE followup_delivery_attempts SET attempt_count = 1 "
                "WHERE attempt_count IS NULL OR attempt_count < 1"
            ))

            delivery_columns = [c['name'] for c in insp.get_columns('followup_deliveries')]
            if 'platform' not in delivery_columns:
                sync_conn.execute(text(
                    "ALTER TABLE followup_deliveries ADD COLUMN platform VARCHAR"
                ))
            if 'external_message_id' not in delivery_columns:
                sync_conn.execute(text(
                    "ALTER TABLE followup_deliveries ADD COLUMN external_message_id TEXT"
                ))

            general_columns_raw = insp.get_columns('bot_general_config')
            general_columns = [c['name'] for c in general_columns_raw]
            if 'ai_processing_message_enabled' not in general_columns:
                sync_conn.execute(text(
                    "ALTER TABLE bot_general_config "
                    "ADD COLUMN ai_processing_message_enabled BOOLEAN DEFAULT FALSE NOT NULL"
                ))
            if 'addressing_style' not in general_columns:
                sync_conn.execute(text(
                    "ALTER TABLE bot_general_config "
                    "ADD COLUMN addressing_style VARCHAR(16) DEFAULT 'informal' NOT NULL"
                ))
            sync_conn.execute(text(
                "UPDATE bot_general_config SET addressing_style = 'informal' "
                "WHERE addressing_style IS NULL OR addressing_style NOT IN ('informal', 'formal')"
            ))
            ai_text_col = next((c for c in general_columns_raw if c.get('name') == 'ai_processing_message_text'), None)
            if ai_text_col is None:
                sync_conn.execute(text(
                    "ALTER TABLE bot_general_config "
                    "ADD COLUMN ai_processing_message_text TEXT DEFAULT 'Думаю...' NOT NULL"
                ))
            elif dialect_name == "postgresql":
                col_type = ai_text_col.get('type')
                is_text = False
                if isinstance(col_type, type) and issubclass(col_type, Text):
                    is_text = True
                elif isinstance(col_type, Text):
                    is_text = True
                elif str(col_type).strip().upper().startswith("TEXT"):
                    is_text = True
                if not is_text:
                    # Changing VARCHAR to TEXT in PostgreSQL does not rewrite table data,
                    # though DDL operations may briefly acquire a table lock.
                    sync_conn.execute(text(
                        "ALTER TABLE bot_general_config "
                        "ALTER COLUMN ai_processing_message_text TYPE TEXT"
                    ))
            if 'ai_processing_message_text_explicit' not in general_columns:
                sync_conn.execute(text(
                    "ALTER TABLE bot_general_config "
                    "ADD COLUMN ai_processing_message_text_explicit BOOLEAN DEFAULT FALSE NOT NULL"
                ))
                sync_conn.execute(text(
                    "UPDATE bot_general_config SET ai_processing_message_text_explicit = "
                    "CASE WHEN TRIM(COALESCE(ai_processing_message_text, '')) <> 'Думаю...' "
                    "THEN TRUE ELSE FALSE END"
                ))
            if 'telegram_default_language' not in general_columns:
                sync_conn.execute(text(
                    "ALTER TABLE bot_general_config "
                    "ADD COLUMN telegram_default_language VARCHAR(8) DEFAULT 'ru' NOT NULL"
                ))
            if 'telegram_language_selection_enabled' not in general_columns:
                sync_conn.execute(text(
                    "ALTER TABLE bot_general_config "
                    "ADD COLUMN telegram_language_selection_enabled BOOLEAN DEFAULT FALSE NOT NULL"
                ))
            if 'telegram_enabled_languages' not in general_columns:
                sync_conn.execute(text(
                    "ALTER TABLE bot_general_config "
                    "ADD COLUMN telegram_enabled_languages TEXT DEFAULT '[\"ru\"]' NOT NULL"
                ))
            if 'multilingual_authoring_enabled' not in general_columns:
                sync_conn.execute(text(
                    "ALTER TABLE bot_general_config "
                    "ADD COLUMN multilingual_authoring_enabled BOOLEAN DEFAULT FALSE NOT NULL"
                ))
            if 'translations_revision' not in general_columns:
                sync_conn.execute(text(
                    "ALTER TABLE bot_general_config "
                    "ADD COLUMN translations_revision INTEGER DEFAULT 0 NOT NULL"
                ))
            if 'reset_topic_on_start' not in general_columns:
                sync_conn.execute(text(
                    "ALTER TABLE bot_general_config "
                    "ADD COLUMN reset_topic_on_start BOOLEAN DEFAULT FALSE NOT NULL"
                ))

            ai_log_columns = [c['name'] for c in insp.get_columns('ai_logs')]
            if 'request_payload' not in ai_log_columns:
                sync_conn.execute(text("ALTER TABLE ai_logs ADD COLUMN request_payload TEXT"))
            if 'request_type' not in ai_log_columns:
                sync_conn.execute(text("ALTER TABLE ai_logs ADD COLUMN request_type VARCHAR DEFAULT 'chat' NOT NULL"))
            if 'platform' not in ai_log_columns:
                sync_conn.execute(text("ALTER TABLE ai_logs ADD COLUMN platform VARCHAR"))
            if 'context_kind' not in ai_log_columns:
                sync_conn.execute(text("ALTER TABLE ai_logs ADD COLUMN context_kind VARCHAR"))
            if 'topic_id' not in ai_log_columns:
                sync_conn.execute(text("ALTER TABLE ai_logs ADD COLUMN topic_id INTEGER"))
            if 'topic_name_snapshot' not in ai_log_columns:
                sync_conn.execute(text("ALTER TABLE ai_logs ADD COLUMN topic_name_snapshot VARCHAR"))
            if 'status' not in ai_log_columns:
                sync_conn.execute(text("ALTER TABLE ai_logs ADD COLUMN status VARCHAR DEFAULT 'success' NOT NULL"))
            if 'request_group_id' not in ai_log_columns:
                sync_conn.execute(text("ALTER TABLE ai_logs ADD COLUMN request_group_id VARCHAR"))
            if 'attempt_no' not in ai_log_columns:
                sync_conn.execute(text("ALTER TABLE ai_logs ADD COLUMN attempt_no INTEGER DEFAULT 1 NOT NULL"))
            if 'attempt_role' not in ai_log_columns:
                sync_conn.execute(text("ALTER TABLE ai_logs ADD COLUMN attempt_role VARCHAR DEFAULT 'primary' NOT NULL"))
            if 'dialogue_id' not in ai_log_columns:
                sync_conn.execute(text("ALTER TABLE ai_logs ADD COLUMN dialogue_id INTEGER"))
            if 'error_type' not in ai_log_columns:
                sync_conn.execute(text("ALTER TABLE ai_logs ADD COLUMN error_type VARCHAR"))
            if 'error_message' not in ai_log_columns:
                sync_conn.execute(text("ALTER TABLE ai_logs ADD COLUMN error_message TEXT"))
            if 'error_classification' not in ai_log_columns:
                sync_conn.execute(text("ALTER TABLE ai_logs ADD COLUMN error_classification VARCHAR"))
            if 'http_status' not in ai_log_columns:
                sync_conn.execute(text("ALTER TABLE ai_logs ADD COLUMN http_status INTEGER"))
            if 'finish_reason' not in ai_log_columns:
                sync_conn.execute(text("ALTER TABLE ai_logs ADD COLUMN finish_reason VARCHAR"))
            if 'prompt_tokens' not in ai_log_columns:
                sync_conn.execute(text("ALTER TABLE ai_logs ADD COLUMN prompt_tokens INTEGER"))
            if 'cached_tokens' not in ai_log_columns:
                sync_conn.execute(text("ALTER TABLE ai_logs ADD COLUMN cached_tokens INTEGER"))
            if 'completion_tokens' not in ai_log_columns:
                sync_conn.execute(text("ALTER TABLE ai_logs ADD COLUMN completion_tokens INTEGER"))
            if 'reasoning_tokens' not in ai_log_columns:
                sync_conn.execute(text("ALTER TABLE ai_logs ADD COLUMN reasoning_tokens INTEGER"))
            if 'usage_json' not in ai_log_columns:
                sync_conn.execute(text("ALTER TABLE ai_logs ADD COLUMN usage_json TEXT"))
            if 'diagnostics_json' not in ai_log_columns:
                sync_conn.execute(text("ALTER TABLE ai_logs ADD COLUMN diagnostics_json TEXT"))
            if 'provider_response_payload' not in ai_log_columns:
                sync_conn.execute(text("ALTER TABLE ai_logs ADD COLUMN provider_response_payload TEXT"))

            try:
                sync_conn.execute(text("CREATE INDEX IF NOT EXISTS idx_ai_logs_request_group ON ai_logs (request_group_id)"))
            except Exception:
                pass


            ai_columns = [c['name'] for c in insp.get_columns('ai_config')]
            if 'memory_mode' not in ai_columns:
                sync_conn.execute(text("ALTER TABLE ai_config ADD COLUMN memory_mode VARCHAR DEFAULT 'reset' NOT NULL"))
            if 'metadata_reset_mode' not in ai_columns:
                sync_conn.execute(text("ALTER TABLE ai_config ADD COLUMN metadata_reset_mode VARCHAR DEFAULT 'reset' NOT NULL"))
            if 'shared_prompt_block' not in ai_columns:
                sync_conn.execute(text("ALTER TABLE ai_config ADD COLUMN shared_prompt_block TEXT DEFAULT '' NOT NULL"))
            if 'service_prompt_block' not in ai_columns:
                sync_conn.execute(text("ALTER TABLE ai_config ADD COLUMN service_prompt_block TEXT"))
            if 'kie_api_key' not in ai_columns:
                sync_conn.execute(text("ALTER TABLE ai_config ADD COLUMN kie_api_key VARCHAR"))
            if 'openrouter_api_key' not in ai_columns:
                sync_conn.execute(text("ALTER TABLE ai_config ADD COLUMN openrouter_api_key VARCHAR"))
            if 'perplexity_api_key' not in ai_columns:
                sync_conn.execute(text("ALTER TABLE ai_config ADD COLUMN perplexity_api_key VARCHAR"))
            if 'deepgram_api_key' not in ai_columns:
                sync_conn.execute(text("ALTER TABLE ai_config ADD COLUMN deepgram_api_key VARCHAR"))
            if 'deepgram_model' not in ai_columns:
                sync_conn.execute(text("ALTER TABLE ai_config ADD COLUMN deepgram_model VARCHAR DEFAULT 'nova-3'"))
            if 'openai_transcription_model' not in ai_columns:
                sync_conn.execute(text("ALTER TABLE ai_config ADD COLUMN openai_transcription_model VARCHAR DEFAULT 'gpt-transcribe'"))
            if 'kie_model' not in ai_columns:
                sync_conn.execute(text("ALTER TABLE ai_config ADD COLUMN kie_model VARCHAR DEFAULT 'gemini-3-flash'"))
            if 'openrouter_model' not in ai_columns:
                sync_conn.execute(text("ALTER TABLE ai_config ADD COLUMN openrouter_model VARCHAR"))
            if 'perplexity_model' not in ai_columns:
                sync_conn.execute(text("ALTER TABLE ai_config ADD COLUMN perplexity_model VARCHAR"))
            if 'kie_base_url' not in ai_columns:
                sync_conn.execute(text("ALTER TABLE ai_config ADD COLUMN kie_base_url VARCHAR DEFAULT 'https://api.kie.ai'"))
            if 'kie_upload_base_url' not in ai_columns:
                sync_conn.execute(text("ALTER TABLE ai_config ADD COLUMN kie_upload_base_url VARCHAR DEFAULT 'https://kieai.redpandaai.co'"))
            if 'kie_transcription_model' not in ai_columns:
                sync_conn.execute(text("ALTER TABLE ai_config ADD COLUMN kie_transcription_model VARCHAR DEFAULT 'elevenlabs/speech-to-text'"))
            if 'kie_credit_alert_threshold' not in ai_columns:
                sync_conn.execute(text("ALTER TABLE ai_config ADD COLUMN kie_credit_alert_threshold FLOAT DEFAULT 0 NOT NULL"))
            if 'kie_credit_alert_sent' not in ai_columns:
                sync_conn.execute(text("ALTER TABLE ai_config ADD COLUMN kie_credit_alert_sent BOOLEAN DEFAULT FALSE NOT NULL"))
            if 'image_generation_provider' not in ai_columns:
                sync_conn.execute(text("ALTER TABLE ai_config ADD COLUMN image_generation_provider VARCHAR DEFAULT 'OpenAI' NOT NULL"))
            if 'image_generation_model' not in ai_columns:
                sync_conn.execute(text("ALTER TABLE ai_config ADD COLUMN image_generation_model VARCHAR DEFAULT 'gpt-image-2' NOT NULL"))
            if 'image_edit_provider' not in ai_columns:
                sync_conn.execute(text("ALTER TABLE ai_config ADD COLUMN image_edit_provider VARCHAR DEFAULT 'KIE' NOT NULL"))
            if 'image_edit_model' not in ai_columns:
                sync_conn.execute(text("ALTER TABLE ai_config ADD COLUMN image_edit_model VARCHAR DEFAULT 'seedream/4.5-edit' NOT NULL"))
            if 'use_proxy' not in ai_columns:
                sync_conn.execute(text("ALTER TABLE ai_config ADD COLUMN use_proxy BOOLEAN DEFAULT TRUE NOT NULL"))
            if 'fallback_timeout' not in ai_columns:
                sync_conn.execute(text("ALTER TABLE ai_config ADD COLUMN fallback_timeout INTEGER DEFAULT 60 NOT NULL"))
            if 'primary_timeout' not in ai_columns:
                sync_conn.execute(text("ALTER TABLE ai_config ADD COLUMN primary_timeout INTEGER DEFAULT 60 NOT NULL"))
                sync_conn.execute(text(
                    "UPDATE ai_config SET primary_timeout = COALESCE(fallback_timeout, 60)"
                ))
            else:
                sync_conn.execute(text(
                    "UPDATE ai_config SET primary_timeout = COALESCE(fallback_timeout, 60) "
                    "WHERE primary_timeout IS NULL"
                ))
            if 'fallback_provider' not in ai_columns:
                sync_conn.execute(text("ALTER TABLE ai_config ADD COLUMN fallback_provider VARCHAR"))
            if 'fallback_model' not in ai_columns:
                sync_conn.execute(text("ALTER TABLE ai_config ADD COLUMN fallback_model VARCHAR"))
            if 'max_output_tokens' not in ai_columns:
                sync_conn.execute(text("ALTER TABLE ai_config ADD COLUMN max_output_tokens INTEGER"))
            if 'deepseek_thinking_enabled' not in ai_columns:
                sync_conn.execute(text("ALTER TABLE ai_config ADD COLUMN deepseek_thinking_enabled BOOLEAN"))
            if 'allow_fallback' not in ai_columns:
                sync_conn.execute(text("ALTER TABLE ai_config ADD COLUMN allow_fallback BOOLEAN DEFAULT FALSE NOT NULL"))
            if 'allow_vision_fallback' not in ai_columns:
                sync_conn.execute(text("ALTER TABLE ai_config ADD COLUMN allow_vision_fallback BOOLEAN DEFAULT FALSE NOT NULL"))
            if 'vision_fallback_provider' not in ai_columns:
                sync_conn.execute(text("ALTER TABLE ai_config ADD COLUMN vision_fallback_provider VARCHAR"))
            if 'vision_fallback_model' not in ai_columns:
                sync_conn.execute(text("ALTER TABLE ai_config ADD COLUMN vision_fallback_model VARCHAR"))
            if 'allow_transcription_fallback' not in ai_columns:
                sync_conn.execute(text("ALTER TABLE ai_config ADD COLUMN allow_transcription_fallback BOOLEAN DEFAULT FALSE NOT NULL"))
            if 'transcription_fallback_provider' not in ai_columns:
                sync_conn.execute(text("ALTER TABLE ai_config ADD COLUMN transcription_fallback_provider VARCHAR"))
            if 'transcription_fallback_model' not in ai_columns:
                sync_conn.execute(text("ALTER TABLE ai_config ADD COLUMN transcription_fallback_model VARCHAR"))
            if 'allow_image_generation' not in ai_columns:
                sync_conn.execute(text("ALTER TABLE ai_config ADD COLUMN allow_image_generation BOOLEAN DEFAULT FALSE NOT NULL"))
            if 'allow_image_edit' not in ai_columns:
                sync_conn.execute(text("ALTER TABLE ai_config ADD COLUMN allow_image_edit BOOLEAN DEFAULT FALSE NOT NULL"))

            _migrate_ai_config_models(sync_conn)
            AIModelSettings.__table__.create(sync_conn, checkfirst=True)

            topic_columns = [c['name'] for c in insp.get_columns('topics')]
            if 'auto_start_dialogue' not in topic_columns:
                sync_conn.execute(text("ALTER TABLE topics ADD COLUMN auto_start_dialogue BOOLEAN DEFAULT FALSE NOT NULL"))

            test_session_columns = [c['name'] for c in insp.get_columns('test_sessions')]
            if 'formula_results' not in test_session_columns:
                sync_conn.execute(text("ALTER TABLE test_sessions ADD COLUMN formula_results TEXT"))
            if 'invocation_topic_id' not in test_session_columns:
                sync_conn.execute(text("ALTER TABLE test_sessions ADD COLUMN invocation_topic_id INTEGER"))
            if 'invocation_dialogue_id' not in test_session_columns:
                sync_conn.execute(text("ALTER TABLE test_sessions ADD COLUMN invocation_dialogue_id INTEGER"))
            if 'invocation_platform' not in test_session_columns:
                sync_conn.execute(text("ALTER TABLE test_sessions ADD COLUMN invocation_platform VARCHAR"))
            if 'question_message_id' not in test_session_columns:
                sync_conn.execute(text("ALTER TABLE test_sessions ADD COLUMN question_message_id BIGINT"))
            if 'deferred_launch_key' not in test_session_columns:
                sync_conn.execute(text("ALTER TABLE test_sessions ADD COLUMN deferred_launch_key VARCHAR(255)"))

            sync_conn.execute(text("""
                INSERT INTO test_attempts (
                    user_id,
                    completed_at,
                    source_session_created_at,
                    platform,
                    topic_id,
                    dialogue_id,
                    report_text,
                    formula_results_json,
                    secret_answers
                )
                SELECT
                    user_id,
                    created_at,
                    created_at,
                    invocation_platform,
                    invocation_topic_id,
                    invocation_dialogue_id,
                    answers,
                    formula_results,
                    secret_answers
                FROM test_sessions
                WHERE is_finished = TRUE AND created_at IS NOT NULL
                ON CONFLICT (user_id, source_session_created_at) DO NOTHING
            """))

            message_columns = [c['name'] for c in insp.get_columns('messages')]
            if 'ai_context_content' not in message_columns:
                sync_conn.execute(text("ALTER TABLE messages ADD COLUMN ai_context_content TEXT"))
            if 'test_attempt_id' not in message_columns:
                sync_conn.execute(text(
                    "ALTER TABLE messages ADD COLUMN test_attempt_id INTEGER "
                    "REFERENCES test_attempts(id) ON DELETE SET NULL"
                ))
            sync_conn.execute(text(
                "CREATE UNIQUE INDEX IF NOT EXISTS idx_messages_test_attempt_unique "
                "ON messages (test_attempt_id)"
            ))

            test_question_columns = [c['name'] for c in insp.get_columns('test_questions')]
            if 'question_snapshot' not in [c['name'] for c in insp.get_columns('test_sessions')]:
                sync_conn.execute(text("ALTER TABLE test_sessions ADD COLUMN question_snapshot TEXT"))
            if 'comment' not in test_question_columns:
                sync_conn.execute(text("ALTER TABLE test_questions ADD COLUMN comment TEXT"))
            if 'variable_name' not in test_question_columns:
                sync_conn.execute(text("ALTER TABLE test_questions ADD COLUMN variable_name VARCHAR"))
            if 'allow_custom_answer' not in test_question_columns:
                sync_conn.execute(text("ALTER TABLE test_questions ADD COLUMN allow_custom_answer BOOLEAN DEFAULT FALSE NOT NULL"))
            if 'buttons_layout' not in test_question_columns:
                sync_conn.execute(text("ALTER TABLE test_questions ADD COLUMN buttons_layout VARCHAR DEFAULT 'vertical' NOT NULL"))
            if 'answer_options_json' not in test_question_columns:
                sync_conn.execute(text("ALTER TABLE test_questions ADD COLUMN answer_options_json TEXT"))

            test_config_columns = [c['name'] for c in insp.get_columns('test_config')]
            if 'show_progress' not in test_config_columns:
                sync_conn.execute(text("ALTER TABLE test_config ADD COLUMN show_progress BOOLEAN DEFAULT TRUE NOT NULL"))
            if 'collect_profile_before_test' not in test_config_columns:
                sync_conn.execute(text("ALTER TABLE test_config ADD COLUMN collect_profile_before_test BOOLEAN DEFAULT TRUE NOT NULL"))
            if 'profile_collect_name' not in test_config_columns:
                sync_conn.execute(text("ALTER TABLE test_config ADD COLUMN profile_collect_name BOOLEAN DEFAULT TRUE NOT NULL"))
            if 'profile_collect_gender' not in test_config_columns:
                sync_conn.execute(text("ALTER TABLE test_config ADD COLUMN profile_collect_gender BOOLEAN DEFAULT TRUE NOT NULL"))
            if 'profile_collect_age' not in test_config_columns:
                sync_conn.execute(text("ALTER TABLE test_config ADD COLUMN profile_collect_age BOOLEAN DEFAULT FALSE NOT NULL"))
            if 'secret_test_enabled' not in test_config_columns:
                sync_conn.execute(text("ALTER TABLE test_config ADD COLUMN secret_test_enabled BOOLEAN DEFAULT TRUE NOT NULL"))
            if 'formulas_enabled' not in test_config_columns:
                sync_conn.execute(text("ALTER TABLE test_config ADD COLUMN formulas_enabled BOOLEAN DEFAULT FALSE NOT NULL"))
            if 'formulas_json' not in test_config_columns:
                sync_conn.execute(text("ALTER TABLE test_config ADD COLUMN formulas_json TEXT"))
            if 'separate_result_prompt_enabled' not in test_config_columns:
                sync_conn.execute(text("ALTER TABLE test_config ADD COLUMN separate_result_prompt_enabled BOOLEAN DEFAULT FALSE NOT NULL"))
            if 'result_prompt_is_final' not in test_config_columns:
                sync_conn.execute(text("ALTER TABLE test_config ADD COLUMN result_prompt_is_final BOOLEAN DEFAULT FALSE NOT NULL"))
            if 'result_system_prompt' not in test_config_columns:
                sync_conn.execute(text("ALTER TABLE test_config ADD COLUMN result_system_prompt TEXT"))
            if 'interpretation_input_mode' not in test_config_columns:
                sync_conn.execute(text("ALTER TABLE test_config ADD COLUMN interpretation_input_mode VARCHAR DEFAULT 'all' NOT NULL"))
            if 'interpretation_selected_variables' not in test_config_columns:
                sync_conn.execute(text("ALTER TABLE test_config ADD COLUMN interpretation_selected_variables TEXT"))

            mailing_columns = [c['name'] for c in insp.get_columns('mailings')]
            if 'recurring_type' not in mailing_columns:
                sync_conn.execute(text("ALTER TABLE mailings ADD COLUMN recurring_type VARCHAR"))
            if 'is_enabled' not in mailing_columns:
                sync_conn.execute(text("ALTER TABLE mailings ADD COLUMN is_enabled BOOLEAN DEFAULT TRUE NOT NULL"))
            if 'platform' not in mailing_columns:
                sync_conn.execute(text("ALTER TABLE mailings ADD COLUMN platform VARCHAR(16)"))

            AutomationDialogueState.__table__.create(sync_conn, checkfirst=True)
            UserAIActivity.__table__.create(sync_conn, checkfirst=True)
            YookassaRecurringAttempt.__table__.create(sync_conn, checkfirst=True)

            sub_columns = [c['name'] for c in insp.get_columns('user_subscriptions')]
            if 'retry_not_before' not in sub_columns:
                sync_conn.execute(text("ALTER TABLE user_subscriptions ADD COLUMN retry_not_before TIMESTAMP"))

            yk_attempt_cols = [c['name'] for c in insp.get_columns('yookassa_recurring_attempts')]
            if 'request_payload' not in yk_attempt_cols:
                sync_conn.execute(text("ALTER TABLE yookassa_recurring_attempts ADD COLUMN request_payload TEXT"))

            # Create safety index if not exists (no swallowed exception)
            sync_conn.execute(text(
                "CREATE UNIQUE INDEX IF NOT EXISTS idx_unresolved_yookassa_attempt "
                "ON yookassa_recurring_attempts (subscription_id) "
                "WHERE status IN ('claimed', 'pending', 'unknown')"
            ))

            verify_yookassa_recurring_safety_schema(sync_conn)
            verify_payment_notification_outbox_schema(sync_conn)

            # Event Reminder Chains subsystem migrations & verification
            DeepLinkNamespace.__table__.create(sync_conn, checkfirst=True)
            if dialect_name == "postgresql" and insp.has_table('deep_link_namespace'):
                try:
                    actual_cks = {c.get("name") for c in insp.get_check_constraints("deep_link_namespace")}
                    if "ck_deep_link_namespace_kind" not in actual_cks:
                        sync_conn.execute(text(
                            "ALTER TABLE deep_link_namespace "
                            "ADD CONSTRAINT ck_deep_link_namespace_kind "
                            "CHECK (kind IN ('event', 'content', 'system'))"
                        ))
                except Exception:
                    pass
            EventScenario.__table__.create(sync_conn, checkfirst=True)
            if dialect_name == "postgresql":
                title_column = next(
                    (column for column in insp.get_columns("event_scenarios") if column["name"] == "title"),
                    None,
                )
                # Legacy schema verifiers report absent columns. The final
                # schema verifier is responsible for failing closed on that case.
                if title_column is not None:
                    current_length = getattr(title_column["type"], "length", None)
                    if current_length is not None and current_length < EVENT_TITLE_MAX_LENGTH:
                        sync_conn.execute(text(
                            f"ALTER TABLE event_scenarios ALTER COLUMN title TYPE VARCHAR({EVENT_TITLE_MAX_LENGTH})"
                        ))
            event_scenario_columns = {c['name'] for c in insp.get_columns('event_scenarios')}
            if 'description' not in event_scenario_columns:
                sync_conn.execute(text("ALTER TABLE event_scenarios ADD COLUMN description TEXT"))
            if 'media_order' not in event_scenario_columns:
                sync_conn.execute(text(
                    "ALTER TABLE event_scenarios ADD COLUMN media_order VARCHAR(16) DEFAULT 'media_top' NOT NULL "
                    "CONSTRAINT ck_event_scenarios_media_order CHECK (media_order IN ('media_top', 'text_top'))"
                ))
            sync_conn.execute(text("UPDATE event_scenarios SET media_order = 'media_top' WHERE media_order IS NULL OR media_order NOT IN ('media_top', 'text_top')"))
            if 'media_mode' not in event_scenario_columns:
                sync_conn.execute(text(
                    "ALTER TABLE event_scenarios ADD COLUMN media_mode VARCHAR(16) DEFAULT 'legacy_auto' NOT NULL "
                    "CONSTRAINT ck_event_scenarios_media_mode CHECK (media_mode IN ('legacy_auto', 'separate', 'caption'))"
                ))
            sync_conn.execute(text("UPDATE event_scenarios SET media_mode = 'legacy_auto' WHERE media_mode IS NULL OR media_mode NOT IN ('legacy_auto', 'separate', 'caption')"))
            EventStep.__table__.create(sync_conn, checkfirst=True)
            event_step_columns = {c['name'] for c in insp.get_columns('event_steps')}
            if 'include_event_details' not in event_step_columns:
                sync_conn.execute(text("ALTER TABLE event_steps ADD COLUMN include_event_details BOOLEAN DEFAULT FALSE NOT NULL"))
            EventRegistration.__table__.create(sync_conn, checkfirst=True)
            EventDelivery.__table__.create(sync_conn, checkfirst=True)
            event_delivery_columns = {c['name'] for c in insp.get_columns('event_deliveries')}
            if 'content_version_snapshot' not in event_delivery_columns:
                sync_conn.execute(text(
                    "ALTER TABLE event_deliveries ADD COLUMN content_version_snapshot INTEGER DEFAULT 1 NOT NULL "
                    "CONSTRAINT ck_event_deliveries_content_version CHECK (content_version_snapshot >= 1)"
                ))
                sync_conn.execute(text(
                    "UPDATE event_deliveries "
                    "SET content_version_snapshot = ("
                    "SELECT content_version FROM event_scenarios "
                    "WHERE event_scenarios.id = event_deliveries.event_id"
                    ") "
                    "WHERE EXISTS ("
                    "SELECT 1 FROM event_scenarios "
                    "WHERE event_scenarios.id = event_deliveries.event_id"
                    ")"
                ))
            else:
                sync_conn.execute(text(
                    "UPDATE event_deliveries "
                    "SET content_version_snapshot = ("
                    "SELECT content_version FROM event_scenarios "
                    "WHERE event_scenarios.id = event_deliveries.event_id"
                    ") "
                    "WHERE (content_version_snapshot IS NULL OR content_version_snapshot < 1) "
                    "AND EXISTS ("
                    "SELECT 1 FROM event_scenarios "
                    "WHERE event_scenarios.id = event_deliveries.event_id"
                    ")"
                ))
            EventDeliveryResolution.__table__.create(sync_conn, checkfirst=True)
            EventScenarioMedia.__table__.create(sync_conn, checkfirst=True)
            EventDeliveryPart.__table__.create(sync_conn, checkfirst=True)

            # Seed system reserved codes in deep_link_namespace
            system_codes = [
                ("sub", "system", None),
                ("ref", "system", None),
                ("test", "system", None),
                ("admin", "system", None),
                ("promo", "system", None),
                ("start_message", "system", "content"),
                ("menu", "system", "content"),
            ]
            if dialect_name == "postgresql":
                sync_conn.execute(text(
                    "INSERT INTO deep_link_namespace (code, kind, reference_id, created_at) "
                    "VALUES (:code, :kind, :ref_id, CURRENT_TIMESTAMP) "
                    "ON CONFLICT (code) DO NOTHING"
                ), [{"code": c, "kind": k, "ref_id": r} for c, k, r in system_codes])
                if insp.has_table('content'):
                    sync_conn.execute(text(
                        "INSERT INTO deep_link_namespace (code, kind, reference_id, created_at) "
                        "SELECT LOWER(TRIM(key)), 'content', key, CURRENT_TIMESTAMP "
                        "FROM content WHERE key IS NOT NULL "
                        "ON CONFLICT (code) DO NOTHING"
                    ))
            else:
                sync_conn.execute(text(
                    "INSERT OR IGNORE INTO deep_link_namespace (code, kind, reference_id, created_at) "
                    "VALUES (:code, :kind, :ref_id, CURRENT_TIMESTAMP)"
                ), [{"code": c, "kind": k, "ref_id": r} for c, k, r in system_codes])
                if insp.has_table('content'):
                    sync_conn.execute(text(
                        "INSERT OR IGNORE INTO deep_link_namespace (code, kind, reference_id, created_at) "
                        "SELECT LOWER(TRIM(key)), 'content', key, CURRENT_TIMESTAMP "
                        "FROM content WHERE key IS NOT NULL"
                    ))

            # Ensure critical composite indexes exist
            try:
                sync_conn.execute(text(
                    "CREATE UNIQUE INDEX IF NOT EXISTS uq_event_delivery_scheduled "
                    "ON event_deliveries (registration_id, step_id, retry_index)"
                ))
            except Exception:
                pass

            try:
                sync_conn.execute(text(
                    "CREATE INDEX IF NOT EXISTS ix_event_deliveries_poll "
                    "ON event_deliveries (status, next_attempt_at, due_at)"
                ))
            except Exception:
                pass

            try:
                sync_conn.execute(text(
                    "CREATE INDEX IF NOT EXISTS ix_event_steps_execution_order "
                    "ON event_steps (event_id, offset_minutes, sort_order, id)"
                ))
            except Exception:
                pass

            try:
                sync_conn.execute(text(
                    "CREATE UNIQUE INDEX IF NOT EXISTS uq_event_deliveries_parent_delivery_id "
                    "ON event_deliveries (parent_delivery_id) WHERE parent_delivery_id IS NOT NULL"
                ))
            except Exception:
                pass

            verify_event_reminder_chains_schema(sync_conn)

            if insp.has_table('ai_incident_notifications'):
                ai_notif_cols = [c['name'] for c in insp.get_columns('ai_incident_notifications')]
                if 'max_attempts' not in ai_notif_cols:
                    sync_conn.execute(text("ALTER TABLE ai_incident_notifications ADD COLUMN max_attempts INTEGER DEFAULT 6 NOT NULL"))
                if 'next_retry_at' not in ai_notif_cols:
                    sync_conn.execute(text("ALTER TABLE ai_incident_notifications ADD COLUMN next_retry_at TIMESTAMP"))
                    sync_conn.execute(text(
                        "UPDATE ai_incident_notifications "
                        "SET next_retry_at = created_at "
                        "WHERE next_retry_at IS NULL AND status IN ('pending', 'processing')"
                    ))

            return legacy_system_messages_migrated

        legacy_system_messages_migrated = await conn.run_sync(_check_and_migrate)

    async with async_session_maker() as session:
        ai_conf = await session.get(AIConfig, 1)
        if not ai_conf:
            session.add(AIConfig(id=1))
        else:
            if not hasattr(ai_conf, 'vision_provider') or ai_conf.vision_provider is None:
                ai_conf.vision_provider = 'Gemini'
            if not hasattr(ai_conf, 'vision_model') or ai_conf.vision_model is None:
                ai_conf.vision_model = 'gemini-3.7-flash'
            if getattr(ai_conf, 'kie_model', None) is None:
                ai_conf.kie_model = 'gemini-3-flash'
            if getattr(ai_conf, 'kie_base_url', None) is None:
                ai_conf.kie_base_url = 'https://api.kie.ai'
            if getattr(ai_conf, 'kie_upload_base_url', None) is None:
                ai_conf.kie_upload_base_url = 'https://kieai.redpandaai.co'
            if getattr(ai_conf, 'kie_transcription_model', None) is None:
                ai_conf.kie_transcription_model = 'elevenlabs/speech-to-text'
            if getattr(ai_conf, 'deepgram_model', None) is None:
                ai_conf.deepgram_model = 'nova-3'
            if getattr(ai_conf, 'openai_transcription_model', None) is None:
                ai_conf.openai_transcription_model = 'gpt-transcribe'
            if getattr(ai_conf, 'kie_credit_alert_threshold', None) is None:
                ai_conf.kie_credit_alert_threshold = 0
            if getattr(ai_conf, 'kie_credit_alert_sent', None) is None:
                ai_conf.kie_credit_alert_sent = False
            if getattr(ai_conf, 'image_generation_provider', None) is None:
                ai_conf.image_generation_provider = 'OpenAI'
            if getattr(ai_conf, 'image_generation_model', None) is None:
                ai_conf.image_generation_model = 'gpt-image-2'
            if getattr(ai_conf, 'image_edit_provider', None) is None:
                ai_conf.image_edit_provider = 'KIE'
            if getattr(ai_conf, 'image_edit_model', None) is None:
                ai_conf.image_edit_model = 'seedream/4.5-edit'
            if getattr(ai_conf, 'memory_mode', None) is None:
                ai_conf.memory_mode = get_memory_mode(ai_conf)
            ai_conf.preserve_topic_context = ai_conf.memory_mode == MEMORY_MODE_TOPIC
            if getattr(ai_conf, 'metadata_reset_mode', None) not in {'reset', 'preserve'}:
                ai_conf.metadata_reset_mode = 'reset'
            if getattr(ai_conf, 'shared_prompt_block', None) is None:
                ai_conf.shared_prompt_block = DEFAULT_SHARED_PROMPT_BLOCK
            if getattr(ai_conf, 'service_prompt_block', None) is None:
                ai_conf.service_prompt_block = DEFAULT_SERVICE_PROMPT_TEMPLATE
            if getattr(ai_conf, 'use_proxy', None) is None:
                ai_conf.use_proxy = True
            if getattr(ai_conf, 'fallback_timeout', None) is None:
                ai_conf.fallback_timeout = 60
            if getattr(ai_conf, 'primary_timeout', None) is None:
                ai_conf.primary_timeout = ai_conf.fallback_timeout

        if ai_conf:
            from sqlalchemy import select
            from provider_models import canonical_provider_name, get_default_model, normalize_deepseek_model

            provider = canonical_provider_name(ai_conf.provider)
            model_field = "kie_model" if provider == "KIE" else f"{provider.lower()}_model"
            model = getattr(ai_conf, model_field, None)
            if not model:
                try:
                    model = get_default_model(provider, channel="chat")
                except Exception:
                    model = None
            if provider == "Deepseek" and model:
                model = normalize_deepseek_model(model)
            if model:
                settings = await session.scalar(
                    select(AIModelSettings).where(
                        AIModelSettings.provider == provider,
                        AIModelSettings.model == model,
                        AIModelSettings.channel == "chat",
                    )
                )
                if settings is None:
                    legacy_reasoning = getattr(ai_conf, "deepseek_thinking_enabled", None)
                    settings = AIModelSettings(
                        provider=provider,
                        model=model,
                        channel="chat",
                        max_output_tokens=getattr(ai_conf, "max_output_tokens", None),
                        temperature=getattr(ai_conf, "temperature", None),
                        reasoning_effort=(
                            "high" if legacy_reasoning is True
                            else "none" if legacy_reasoning is False
                            else "auto"
                        ) if provider == "Deepseek" else None,
                    )
                    session.add(settings)

        sub_conf = await session.get(SubscriptionConfig, 1)
        if not sub_conf:
            session.add(SubscriptionConfig(id=1))

        test_conf = await session.get(TestConfig, 1)
        if not test_conf:
            session.add(TestConfig(id=1))
        elif test_conf.test_system_prompt is None:
            test_conf.test_system_prompt = "Ты — психолог Алёны Верловицкой. Действуй строго по разделу 'ЗАДАЧА 1: СЦЕНАРИСТ'. Твоя цель: написать историю персонажа-двойника. Не показывай цифры. Только история."
        else:
            if getattr(test_conf, 'show_progress', None) is None:
                test_conf.show_progress = True
            if getattr(test_conf, 'collect_profile_before_test', None) is None:
                test_conf.collect_profile_before_test = True
            if getattr(test_conf, 'profile_collect_name', None) is None:
                test_conf.profile_collect_name = True
            if getattr(test_conf, 'profile_collect_gender', None) is None:
                test_conf.profile_collect_gender = True
            if getattr(test_conf, 'profile_collect_age', None) is None:
                test_conf.profile_collect_age = False
            if getattr(test_conf, 'secret_test_enabled', None) is None:
                test_conf.secret_test_enabled = True
            if getattr(test_conf, 'formulas_enabled', None) is None:
                test_conf.formulas_enabled = False
            if getattr(test_conf, 'separate_result_prompt_enabled', None) is None:
                test_conf.separate_result_prompt_enabled = False
            if getattr(test_conf, 'result_prompt_is_final', None) is None:
                test_conf.result_prompt_is_final = False
            if getattr(test_conf, 'interpretation_input_mode', None) is None:
                test_conf.interpretation_input_mode = 'all'

        general_conf = await session.get(BotGeneralConfig, 1)
        if not general_conf:
            # One-time migration from the former test-specific storage keeps the
            # behavior of existing bots while removing the runtime dependency.
            general_conf = BotGeneralConfig(
                id=1,
                profile_collect_name=bool(getattr(test_conf, 'profile_collect_name', True)),
                profile_collect_gender=bool(getattr(test_conf, 'profile_collect_gender', True)),
                profile_collect_age=bool(getattr(test_conf, 'profile_collect_age', False)),
                ai_processing_message_enabled=False,
                ai_processing_message_text=DEFAULT_AI_PROCESSING_MESSAGE_TEXT,
                ai_processing_message_text_explicit=False,
                addressing_style=DEFAULT_ADDRESSING_STYLE,
                telegram_default_language='ru',
                telegram_language_selection_enabled=False,
                telegram_enabled_languages='["ru"]',
                translations_revision=0,
                reset_topic_on_start=False,
            )
            session.add(general_conf)
        else:
            if getattr(general_conf, 'ai_processing_message_enabled', None) is None:
                general_conf.ai_processing_message_enabled = False
            if getattr(general_conf, 'ai_processing_message_text', None) is None:
                general_conf.ai_processing_message_text = DEFAULT_AI_PROCESSING_MESSAGE_TEXT
            if getattr(general_conf, 'ai_processing_message_text_explicit', None) is None:
                general_conf.ai_processing_message_text_explicit = (
                    str(getattr(general_conf, 'ai_processing_message_text', '') or '').strip()
                    != DEFAULT_AI_PROCESSING_MESSAGE_TEXT
                )
            if getattr(general_conf, 'addressing_style', None) not in ADDRESSING_STYLES:
                general_conf.addressing_style = DEFAULT_ADDRESSING_STYLE
            if getattr(general_conf, 'telegram_default_language', None) is None:
                general_conf.telegram_default_language = 'ru'
            if getattr(general_conf, 'telegram_language_selection_enabled', None) is None:
                general_conf.telegram_language_selection_enabled = False
            if getattr(general_conf, 'telegram_enabled_languages', None) is None:
                general_conf.telegram_enabled_languages = '["ru"]'
            if getattr(general_conf, 'translations_revision', None) is None:
                general_conf.translations_revision = 0
            if getattr(general_conf, 'reset_topic_on_start', None) is None:
                general_conf.reset_topic_on_start = False

        from sqlalchemy import select

        for bot_scope in BOT_SCOPES:
            addressing_config = await session.get(BotAddressingConfig, bot_scope)
            if addressing_config is None:
                session.add(BotAddressingConfig(
                    bot_scope=bot_scope,
                    addressing_style=getattr(general_conf, 'addressing_style', DEFAULT_ADDRESSING_STYLE),
                ))
            elif addressing_config.addressing_style not in ADDRESSING_STYLES:
                addressing_config.addressing_style = DEFAULT_ADDRESSING_STYLE

        if legacy_system_messages_migrated:
            telegram_system_messages = (
                await session.execute(
                    select(BotSystemMessage).where(BotSystemMessage.bot_scope == DEFAULT_BOT_SCOPE)
                )
            ).scalars().all()
            for telegram_message in telegram_system_messages:
                max_message = await session.scalar(
                    select(BotSystemMessage).where(
                        BotSystemMessage.bot_scope == "max",
                        BotSystemMessage.translation_key == telegram_message.translation_key,
                        BotSystemMessage.locale == telegram_message.locale,
                        BotSystemMessage.addressing_style == telegram_message.addressing_style,
                    )
                )
                if max_message is None:
                    session.add(BotSystemMessage(
                        bot_scope="max",
                        translation_key=telegram_message.translation_key,
                        locale=telegram_message.locale,
                        addressing_style=telegram_message.addressing_style,
                        text=telegram_message.text,
                        updated_at=telegram_message.updated_at,
                    ))

        # Seed default content sections for new bots (won't overwrite existing)
        default_content = [
            Content(key="start_message", button_title=None, is_visible=True, text_content="Приветствие не настроено.", content_order="text_top", sort_order=0),
            Content(key="menu",          button_title=None, is_visible=True, text_content="Раздел меню пока не настроен.", content_order="text_top", sort_order=0),
            Content(key="about_me",      button_title="Об авторе",   is_visible=True,  text_content="", content_order="media_top", sort_order=1),
            Content(key="about",         button_title="О методе",    is_visible=True,  text_content="", content_order="media_top", sort_order=2),
            Content(key="disclaimer",    button_title="Дисклеймер",  is_visible=False, text_content="", content_order="text_top",  sort_order=3),
        ]
        for item in default_content:
            existing = await session.get(Content, item.key)
            if not existing:
                session.add(item)

        from result_history import backfill_test_history_messages

        await backfill_test_history_messages(session)
        await session.commit()

        await sync_deep_link_namespace(session)


class UserTopicState(Base):
    __tablename__ = 'user_topic_states'
    user_id = Column(BigInteger, ForeignKey('users.id'), primary_key=True)
    topic_id = Column(Integer, primary_key=True)
    dialogue_id = Column(Integer, nullable=False)


class AutomationConversationState(Base):
    """Current algorithm state scoped to one dialogue and one topic."""

    __tablename__ = 'automation_conversation_states'
    __table_args__ = (
        UniqueConstraint('user_id', 'dialogue_id', 'topic_id', name='uq_automation_state_scope'),
        Index('idx_automation_state_step', 'topic_id', 'current_step'),
    )
    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(BigInteger, ForeignKey('users.id', ondelete='CASCADE'), nullable=False)
    dialogue_id = Column(Integer, nullable=False)
    # Zero is the main dialogue without a selected topic.
    topic_id = Column(Integer, nullable=False, default=0)
    current_step = Column(String, nullable=True)
    current_state_json = Column(Text, default='{}', nullable=False)
    metadata_json = Column(Text, default='{}', nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)


class AutomationDialogueState(Base):
    """Global algorithm metadata scoped to one user and dialogue across all topics."""

    __tablename__ = 'automation_dialogue_states'
    __table_args__ = (
        UniqueConstraint('user_id', 'dialogue_id', name='uq_automation_dialogue_states_user_dialogue'),
    )
    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(BigInteger, ForeignKey('users.id', ondelete='CASCADE'), nullable=False)
    dialogue_id = Column(Integer, nullable=False, default=1)
    metadata_json = Column(Text, default='{}', nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)


class UserAIActivity(Base):
    """Tracks the last outbound user-driven AI activity per user and scope."""

    __tablename__ = 'user_ai_activities'
    __table_args__ = (
        UniqueConstraint('user_id', 'scope_key', name='uq_user_ai_activities_user_scope'),
    )
    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(BigInteger, ForeignKey('users.id', ondelete='CASCADE'), nullable=False)
    scope_key = Column(String, nullable=False)
    last_request_at = Column(DateTime, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)


class AutomationStepTransition(Base):
    """Append-only stage history used for funnel/algorithm statistics."""

    __tablename__ = 'automation_step_transitions'
    __table_args__ = (
        Index('idx_automation_transition_scope', 'user_id', 'dialogue_id', 'topic_id'),
        Index('idx_automation_transition_step_ts', 'topic_id', 'current_step', 'created_at'),
    )
    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(BigInteger, ForeignKey('users.id', ondelete='CASCADE'), nullable=False)
    dialogue_id = Column(Integer, nullable=False)
    topic_id = Column(Integer, nullable=False, default=0)
    previous_step = Column(String, nullable=True)
    current_step = Column(String, nullable=False)
    state_json = Column(Text, default='{}', nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)


class AutomationMetadataRecord(Base):
    __tablename__ = 'automation_metadata_records'
    __table_args__ = (
        Index('idx_automation_metadata_scope', 'user_id', 'dialogue_id', 'topic_id', 'created_at'),
    )
    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(BigInteger, ForeignKey('users.id', ondelete='CASCADE'), nullable=False)
    dialogue_id = Column(Integer, nullable=False)
    topic_id = Column(Integer, nullable=False, default=0)
    save_mode = Column(String, default='merge', nullable=False)
    data_json = Column(Text, default='{}', nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)


class AutomationEvent(Base):
    __tablename__ = 'automation_events'
    __table_args__ = (
        Index('idx_automation_event_pending', 'processed_at', 'created_at'),
        Index('idx_automation_event_scope', 'user_id', 'dialogue_id', 'topic_id'),
    )
    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(BigInteger, ForeignKey('users.id', ondelete='CASCADE'), nullable=False)
    dialogue_id = Column(Integer, nullable=False)
    topic_id = Column(Integer, nullable=False, default=0)
    name = Column(String, nullable=False)
    state_json = Column(Text, default='{}', nullable=False)
    metadata_json = Column(Text, default='{}', nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    processing_started_at = Column(DateTime, nullable=True)
    processed_at = Column(DateTime, nullable=True)


class AutomationHandler(Base):
    __tablename__ = 'automation_handlers'
    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String, nullable=False)
    description = Column(Text, nullable=True)
    is_active = Column(Boolean, default=False, nullable=False)
    all_topics = Column(Boolean, default=False, nullable=False)
    include_main_dialogue = Column(Boolean, default=True, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)
    topics = relationship('Topic', secondary=event_handler_topic_association)
    conditions = relationship(
        'AutomationCondition',
        back_populates='handler',
        cascade='all, delete-orphan',
        order_by='AutomationCondition.sort_order',
    )
    actions = relationship(
        'AutomationAction',
        back_populates='handler',
        cascade='all, delete-orphan',
        order_by='AutomationAction.sort_order',
    )


class AutomationCondition(Base):
    __tablename__ = 'automation_conditions'
    id = Column(Integer, primary_key=True, autoincrement=True)
    handler_id = Column(Integer, ForeignKey('automation_handlers.id', ondelete='CASCADE'), nullable=False)
    condition_type = Column(String, nullable=False)
    field_path = Column(String, nullable=True)
    operator = Column(String, default='equals', nullable=False)
    expected_value = Column(Text, nullable=False)
    sort_order = Column(Integer, default=0, nullable=False)
    handler = relationship('AutomationHandler', back_populates='conditions')


class AutomationAction(Base):
    __tablename__ = 'automation_actions'
    id = Column(Integer, primary_key=True, autoincrement=True)
    handler_id = Column(Integer, ForeignKey('automation_handlers.id', ondelete='CASCADE'), nullable=False)
    action_type = Column(String, nullable=False)
    recipient_type = Column(String, nullable=True)
    recipient_user_id = Column(BigInteger, nullable=True)
    message_template = Column(Text, nullable=True)
    metadata_json = Column(Text, nullable=True)
    sort_order = Column(Integer, default=0, nullable=False)
    handler = relationship('AutomationHandler', back_populates='actions')


class AutomationActionExecution(Base):
    __tablename__ = 'automation_action_executions'
    __table_args__ = (
        UniqueConstraint('event_id', 'action_id', name='uq_automation_action_event'),
        Index('idx_automation_execution_event', 'event_id'),
    )
    id = Column(Integer, primary_key=True, autoincrement=True)
    event_id = Column(Integer, ForeignKey('automation_events.id', ondelete='CASCADE'), nullable=False)
    handler_id = Column(Integer, ForeignKey('automation_handlers.id', ondelete='CASCADE'), nullable=False)
    action_id = Column(Integer, ForeignKey('automation_actions.id', ondelete='CASCADE'), nullable=False)
    executed_at = Column(DateTime, default=datetime.utcnow, nullable=False)


class AutomationMessageDelivery(Base):
    """Per-recipient delivery receipt for idempotent admin notifications."""

    __tablename__ = 'automation_message_deliveries'
    __table_args__ = (
        UniqueConstraint(
            'event_id',
            'action_id',
            'recipient_id',
            name='uq_automation_message_recipient',
        ),
        Index('idx_automation_message_delivery_event', 'event_id'),
    )
    id = Column(Integer, primary_key=True, autoincrement=True)
    event_id = Column(Integer, ForeignKey('automation_events.id', ondelete='CASCADE'), nullable=False)
    handler_id = Column(Integer, ForeignKey('automation_handlers.id', ondelete='CASCADE'), nullable=False)
    action_id = Column(Integer, ForeignKey('automation_actions.id', ondelete='CASCADE'), nullable=False)
    recipient_id = Column(BigInteger, nullable=False)
    delivered_at = Column(DateTime, default=datetime.utcnow, nullable=False)


class FollowupCampaign(Base):
    __tablename__ = 'followup_campaigns'
    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String, nullable=False)
    is_active = Column(Boolean, default=False, nullable=False)
    all_topics = Column(Boolean, default=False, nullable=False)
    include_main_dialogue = Column(Boolean, default=True, nullable=False)
    stage_mode = Column(String, default='all', nullable=False)
    stage_values = Column(Text, default='', nullable=False)
    stage_include_unset = Column(Boolean, default=True, server_default=text('TRUE'), nullable=False)
    metadata_field_path = Column(String, nullable=True)
    metadata_operator = Column(String, nullable=True)
    metadata_expected_value = Column(Text, nullable=True)
    stop_events = Column(Text, default='', nullable=False)
    timezone = Column(String, default='Europe/Moscow', nullable=False)
    quiet_start_minute = Column(Integer, default=22 * 60, nullable=False)
    quiet_end_minute = Column(Integer, default=9 * 60, nullable=False)
    jitter_min_seconds = Column(Integer, default=0, nullable=False)
    jitter_max_seconds = Column(Integer, default=0, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)
    topics = relationship('Topic', secondary=followup_campaign_topic_association)
    steps = relationship(
        'FollowupStep',
        back_populates='campaign',
        cascade='all, delete-orphan',
        order_by='FollowupStep.sort_order',
    )
    runs = relationship('FollowupRun', back_populates='campaign', cascade='all, delete-orphan')


class FollowupStep(Base):
    __tablename__ = 'followup_steps'
    id = Column(Integer, primary_key=True, autoincrement=True)
    campaign_id = Column(Integer, ForeignKey('followup_campaigns.id', ondelete='CASCADE'), nullable=False)
    sort_order = Column(Integer, default=0, nullable=False)
    delay_minutes = Column(Integer, nullable=False)
    message_type = Column(String, default='static', nullable=False)
    message_text = Column(Text, nullable=True)
    ai_instruction = Column(Text, nullable=True)
    campaign = relationship('FollowupCampaign', back_populates='steps')


class FollowupRun(Base):
    __tablename__ = 'followup_runs'
    __table_args__ = (
        UniqueConstraint(
            'campaign_id', 'user_id', 'dialogue_id', 'topic_id',
            name='uq_followup_run_scope',
        ),
        Index('idx_followup_run_due', 'status', 'due_at'),
    )
    id = Column(Integer, primary_key=True, autoincrement=True)
    campaign_id = Column(Integer, ForeignKey('followup_campaigns.id', ondelete='CASCADE'), nullable=False)
    user_id = Column(BigInteger, ForeignKey('users.id', ondelete='CASCADE'), nullable=False)
    dialogue_id = Column(Integer, nullable=False)
    topic_id = Column(Integer, nullable=False, default=0)
    next_step_index = Column(Integer, default=0, nullable=False)
    generation = Column(Integer, default=1, nullable=False)
    last_activity_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    due_at = Column(DateTime, nullable=False)
    status = Column(String, default='active', nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)
    campaign = relationship('FollowupCampaign', back_populates='runs')


class FollowupDelivery(Base):
    __tablename__ = 'followup_deliveries'
    __table_args__ = (
        UniqueConstraint('run_id', 'generation', 'step_id', name='uq_followup_delivery_step'),
    )
    id = Column(Integer, primary_key=True, autoincrement=True)
    run_id = Column(Integer, ForeignKey('followup_runs.id', ondelete='CASCADE'), nullable=False)
    step_id = Column(Integer, ForeignKey('followup_steps.id', ondelete='CASCADE'), nullable=False)
    generation = Column(Integer, default=1, nullable=False)
    sent_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    telegram_message_id = Column(BigInteger, nullable=True)
    platform = Column(String, nullable=True)
    external_message_id = Column(Text, nullable=True)


class FollowupDeliveryAttempt(Base):
    __tablename__ = 'followup_delivery_attempts'
    __table_args__ = (
        UniqueConstraint(
            'run_id', 'generation', 'step_index',
            name='uq_followup_delivery_attempt_step',
        ),
        Index('idx_followup_delivery_attempt_status', 'status', 'claimed_at'),
    )
    id = Column(Integer, primary_key=True, autoincrement=True)
    run_id = Column(Integer, ForeignKey('followup_runs.id', ondelete='CASCADE'), nullable=False)
    step_id = Column(Integer, ForeignKey('followup_steps.id', ondelete='SET NULL'), nullable=True)
    step_index = Column(Integer, nullable=False)
    generation = Column(Integer, nullable=False)
    claim_token = Column(String, unique=True, nullable=False)
    status = Column(String, default='claimed', nullable=False)
    claimed_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    finished_at = Column(DateTime, nullable=True)
    error_text = Column(Text, nullable=True)
    attempt_count = Column(Integer, default=1, server_default=text('1'), nullable=False)


class CardSpreadState(Base):
    __tablename__ = 'card_spread_states'

    user_id = Column(BigInteger, ForeignKey('users.id', ondelete='CASCADE'), primary_key=True)
    state_json = Column(Text, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)


class RobokassaPayment(Base):
    __tablename__ = 'robokassa_payments'
    __table_args__ = (
        Index('idx_robokassa_user_status', 'user_id', 'status'),
    )
    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(BigInteger, ForeignKey('users.id'), nullable=False)
    plan_id = Column(Integer, ForeignKey('subscription_plans.id'), nullable=False)
    promo_code = Column(String, nullable=True)
    amount = Column(Float, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)
    expires_at = Column(DateTime, nullable=True)
    status = Column(String, default='pending', nullable=False)
    replaced_by_payment_id = Column(Integer, ForeignKey('robokassa_payments.id'), nullable=True)


class YookassaPayment(Base):
    __tablename__ = 'yookassa_payments'
    payment_id = Column(String, primary_key=True)
    user_id = Column(BigInteger, ForeignKey('users.id'), nullable=True)
    plan_id = Column(Integer, ForeignKey('subscription_plans.id'), nullable=True)
    amount = Column(Float, nullable=False)
    status = Column(String, nullable=False, default='pending')
    payment_method_id = Column(String, nullable=True)
    is_recurring = Column(Boolean, nullable=False, default=False)
    created_at = Column(DateTime, default=datetime.utcnow)
    processed_at = Column(DateTime, nullable=True)


class YookassaRecurringAttempt(Base):
    __tablename__ = 'yookassa_recurring_attempts'
    __table_args__ = (
        Index(
            'idx_unresolved_yookassa_attempt',
            'subscription_id',
            unique=True,
            postgresql_where=text("status IN ('claimed', 'pending', 'unknown')"),
            sqlite_where=text("status IN ('claimed', 'pending', 'unknown')"),
        ),
    )

    id = Column(Integer, primary_key=True, autoincrement=True)
    subscription_id = Column(Integer, ForeignKey('user_subscriptions.id'), nullable=False, index=True)
    user_id = Column(BigInteger, ForeignKey('users.id'), nullable=False, index=True)
    plan_id = Column(Integer, ForeignKey('subscription_plans.id'), nullable=False)
    idempotency_key = Column(String, nullable=False, unique=True, index=True)
    amount = Column(Float, nullable=False)
    payment_method_id = Column(String, nullable=False)
    request_payload = Column(Text, nullable=True)
    status = Column(String, nullable=False, default='claimed', index=True)
    payment_id = Column(String, nullable=True, index=True)
    attempt_started_at = Column(DateTime, nullable=False, default=datetime.utcnow)
    last_reconciled_at = Column(DateTime, nullable=True)
    cancellation_reason = Column(String, nullable=True)
    error_code = Column(String, nullable=True)
    error_message = Column(Text, nullable=True)
    client_context = Column(String, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)


class TopicMediaDeck(Base):
    __tablename__ = 'topic_media_deck'
    __table_args__ = {'extend_existing': True}
    topic_id = Column(Integer, ForeignKey('topics.id', ondelete='CASCADE'), primary_key=True)
    deck_name = Column(String, primary_key=True)
    topic = relationship("Topic", back_populates="media_decks")


class MediaCollection(Base):
    __tablename__ = 'media_collections'
    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String, nullable=False, unique=True)
    media_files = relationship("MediaLibrary", secondary=media_collection_items, back_populates="collections")
    topics = relationship("Topic", secondary=topic_collection_association, back_populates="media_collections")


class MediaLibrary(Base):
    __tablename__ = 'media_library'
    __table_args__ = (
        Index('idx_media_topic_category', 'topic_id', 'category', 'media_type'),
    )
    id = Column(Integer, primary_key=True, autoincrement=True)
    topic_id = Column(Integer, ForeignKey('topics.id'), nullable=True)
    file_id = Column(String, nullable=False)
    source_platform = Column(String, nullable=True)
    source_url = Column(String, nullable=True)
    source_image_bytes = deferred(Column(LargeBinary, nullable=True))
    file_name = Column(String, nullable=True)
    category = Column(String, nullable=True)
    description = Column(Text, nullable=True)
    media_type = Column(String, nullable=False)
    render_template_enabled = Column(Boolean, nullable=False, default=False, server_default=text('false'))
    render_template_config = Column(JSON, nullable=True)
    collections = relationship("MediaCollection", secondary=media_collection_items, back_populates="media_files")


class PaymentNotificationOutbox(Base):
    __tablename__ = 'payment_notification_outbox'
    __table_args__ = (
        Index('uq_outbox_unique_key', 'unique_key', unique=True),
        Index('ix_outbox_worker_scan', 'status', 'next_retry_at'),
        Index('ix_outbox_lease_recovery', 'status', 'lease_until'),
    )

    id = Column(BigInteger().with_variant(Integer, "sqlite"), primary_key=True, autoincrement=True)
    unique_key = Column(String(255), nullable=False, unique=True)
    provider = Column(String(64), nullable=False)
    payment_id = Column(String(128), nullable=True)
    attempt_id = Column(BigInteger, nullable=True)
    recipient_id = Column(BigInteger, nullable=False, index=True)
    event_type = Column(String(64), nullable=False)
    event_payload_json = Column(Text, nullable=False)
    status = Column(String(32), nullable=False, default='pending')
    claim_token = Column(String(64), nullable=True)
    lease_until = Column(DateTime, nullable=True)
    attempts = Column(Integer, nullable=False, default=0)
    max_attempts = Column(Integer, nullable=False, default=7)
    next_retry_at = Column(DateTime, nullable=False)
    last_error = Column(Text, nullable=True)
    delivered_at = Column(DateTime, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)


# ============================================================================
# AI Incident Management Models
# ============================================================================

class AIProviderIncidentModel(Base):
    __tablename__ = 'ai_provider_incidents'
    __table_args__ = (
        Index(
            'uq_active_ai_incident',
            'origin_instance_id',
            'provider',
            'credential_scope',
            'operation',
            'model_scope',
            'incident_type',
            unique=True,
            sqlite_where=text("status = 'active'"),
            postgresql_where=text("status = 'active'"),
        ),
        Index(
            'uq_transient_ai_incident',
            'origin_instance_id',
            'provider',
            'credential_scope',
            'operation',
            'model_scope',
            'incident_type',
            unique=True,
            sqlite_where=text("status = 'transient'"),
            postgresql_where=text("status = 'transient'"),
        ),
        Index(
            'uq_superseded_ai_incident',
            'origin_instance_id',
            'provider',
            'credential_scope',
            'operation',
            'model_scope',
            'incident_type',
            unique=True,
            sqlite_where=text("status = 'superseded'"),
            postgresql_where=text("status = 'superseded'"),
        ),
        Index('ix_ai_incident_lookup', 'origin_instance_id', 'status'),
    )

    id = Column(Integer, primary_key=True, autoincrement=True)
    origin_instance_id = Column(String(64), nullable=False)
    companion_instance_id = Column(String(64), nullable=True)
    provider = Column(String(64), nullable=False)
    credential_scope = Column(String(64), nullable=False)
    operation = Column(String(64), nullable=False)
    model_scope = Column(String(128), nullable=False, default='*')
    incident_type = Column(String(64), nullable=False)
    evidence_tier = Column(String(32), nullable=False, default='CONFIRMED_STRUCTURED')
    detail_code = Column(String(128), nullable=False, default='unspecified')
    http_status = Column(Integer, nullable=True)
    classification_source = Column(String(64), nullable=False, default='provider_structured')
    status = Column(String(32), nullable=False, default='active')  # 'active', 'resolved', 'superseded'
    occurrence_count = Column(Integer, nullable=False, default=1)
    reminder_cycle = Column(Integer, nullable=False, default=0)
    first_seen_at = Column(DateTime, nullable=False, default=datetime.utcnow)
    last_seen_at = Column(DateTime, nullable=False, default=datetime.utcnow)
    last_alerted_at = Column(DateTime, nullable=True)
    resolved_at = Column(DateTime, nullable=True)


class AIIncidentNotificationModel(Base):
    __tablename__ = 'ai_incident_notifications'
    __table_args__ = (
        Index('uq_ai_notif_cycle', 'incident_id', 'event_type', 'cycle_index', 'recipient_id', unique=True),
        Index('ix_ai_notif_worker_scan', 'authorized_instance_id', 'status', 'next_retry_at'),
        Index('ix_ai_notif_lease_recovery', 'authorized_instance_id', 'status', 'lease_until'),
    )

    id = Column(BigInteger().with_variant(Integer, "sqlite"), primary_key=True, autoincrement=True)
    incident_id = Column(Integer, ForeignKey('ai_provider_incidents.id', ondelete='CASCADE'), nullable=False)
    event_type = Column(String(32), nullable=False)               # 'opened', 'repeat_reminder', 'resolved', 'fallback_used'
    cycle_index = Column(Integer, nullable=False, default=0)
    recipient_id = Column(BigInteger, nullable=False)             # Telegram ID администратора
    authorized_instance_id = Column(String(64), nullable=False)   # PM2-имя companion Telegram-бота, имеющего BOT_TOKEN
    message_text = Column(Text, nullable=False)
    status = Column(String(32), nullable=False, default='pending')# 'pending', 'processing', 'delivered', 'failed_terminal', 'cancelled'
    claim_token = Column(String(64), nullable=True)
    lease_until = Column(DateTime, nullable=True)
    attempts = Column(Integer, nullable=False, default=0)
    max_attempts = Column(Integer, nullable=False, default=6)
    next_retry_at = Column(DateTime, nullable=True, default=datetime.utcnow)
    delivered_at = Column(DateTime, nullable=True)
    last_error = Column(Text, nullable=True)
    created_at = Column(DateTime, nullable=False, default=datetime.utcnow)
    updated_at = Column(DateTime, nullable=False, default=datetime.utcnow, onupdate=datetime.utcnow)


# ============================================================================
# Certificate Followup Scenario Models
# ============================================================================

class CertificateFollowupConfig(Base):
    """Deprecated legacy table retained for FK compatibility and safe rollback."""
    __tablename__ = 'certificate_followup_configs'

    id = Column(Integer, primary_key=True, autoincrement=True)
    media_id = Column(Integer, ForeignKey('media_library.id', ondelete='CASCADE'), nullable=False, unique=True, index=True)
    topic_id = Column(Integer, ForeignKey('topics.id', ondelete='CASCADE'), nullable=True, index=True)
    is_active = Column(Boolean, default=False, nullable=False)
    caption_template = Column(Text, nullable=False)
    invitation_text = Column(Text, nullable=False)
    buttons_config_json = Column(Text, nullable=True)
    target_stage = Column(String(64), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)


class CertificateIssuanceReceipt(Base):
    """
    Durable receipt for deterministic media template issuance.
    Separates three phases: document delivery (status), server event & deferred DATA
    recording (event_status), and automatic AI continuation (continuation_status),
    guarded by claim_token / lease_until / send_started_at fencing.
    """
    __tablename__ = 'certificate_issuance_receipts'
    __table_args__ = (
        UniqueConstraint('user_id', 'topic_id', 'dialogue_id', 'issuance_key', name='uq_cert_issuance_receipt'),
        Index('idx_cert_receipt_status', 'user_id', 'status'),
        Index('idx_cert_receipt_lease', 'status', 'lease_until'),
    )

    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(BigInteger, ForeignKey('users.id', ondelete='CASCADE'), nullable=False)
    topic_id = Column(Integer, nullable=False, default=0)
    dialogue_id = Column(Integer, nullable=False)
    issuance_key = Column(String(128), nullable=False)
    # Delivery phase: 'started', 'sending_cert', 'failed_before_send', 'failed' (legacy, non-retryable),
    # 'uncertain' (document delivery uncertain), 'cert_sent', 'resuming_invite' (legacy), 'completed'
    status = Column(String(32), default='started', nullable=False)
    config_id = Column(Integer, ForeignKey('certificate_followup_configs.id', ondelete='SET NULL'), nullable=True)
    chat_id = Column(BigInteger, nullable=True)
    certificate_message_id = Column(String(64), nullable=True)
    invitation_message_id = Column(String(64), nullable=True)  # legacy
    deferred_data_json = Column(Text, nullable=True)
    issued_snapshot_json = Column(Text, nullable=True)
    event_status = Column(String(32), nullable=True)  # None, 'pending', 'recorded'
    event_message_id = Column(Integer, nullable=True)
    event_recorded_at = Column(DateTime, nullable=True)
    continuation_status = Column(String(32), nullable=True)  # None, 'pending', 'running', 'completed', 'failed', 'uncertain', 'skipped'
    continuation_message_id = Column(String(64), nullable=True)
    continuation_attempts = Column(Integer, default=0, server_default=text('0'), nullable=False)
    continuation_error = Column(Text, nullable=True)
    claim_token = Column(String(64), nullable=True)
    lease_until = Column(DateTime, nullable=True)
    send_started_at = Column(DateTime, nullable=True)
    selected_button_id = Column(String(64), nullable=True)  # legacy
    selected_at = Column(DateTime, nullable=True)  # legacy
    error_details = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=True)
    completed_at = Column(DateTime, nullable=True)


# ============================================================================
# Event Reminder Chains Subsystem Models (Revision 11)
# ============================================================================

class DeepLinkNamespace(Base):
    """Unified start code reservation registry protecting start deep-links."""

    __tablename__ = 'deep_link_namespace'
    __table_args__ = (
        CheckConstraint("kind IN ('event', 'content', 'system')", name="ck_deep_link_namespace_kind"),
    )

    # Unbounded String matches Content.key without truncation (> 255 chars preserved)
    code = Column(String, primary_key=True)
    kind = Column(String(16), nullable=False)  # 'event', 'content', 'system'
    reference_id = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)


class EventScenario(Base):
    """Event scenario definition for webinars and in-person meetings."""

    __tablename__ = 'event_scenarios'
    __table_args__ = (
        CheckConstraint("event_type IN ('webinar', 'meeting')", name="ck_event_scenarios_type"),
        CheckConstraint("duration_minutes >= 15 AND duration_minutes <= 1440", name="ck_event_scenarios_duration"),
        CheckConstraint("schedule_revision >= 1", name="ck_event_scenarios_revision"),
        CheckConstraint("content_version >= 1", name="ck_event_scenarios_content_version"),
        CheckConstraint("media_order IN ('media_top', 'text_top')", name="ck_event_scenarios_media_order"),
        CheckConstraint("media_mode IN ('legacy_auto', 'separate', 'caption')", name="ck_event_scenarios_media_mode"),
        CheckConstraint(
            "((event_type = 'webinar' AND link IS NOT NULL AND length(trim(link)) > 0 AND place IS NULL) "
            "OR (event_type = 'meeting' AND place IS NOT NULL AND length(trim(place)) > 0))",
            name="ck_event_scenarios_location",
        ),
    )

    id = Column(Integer, primary_key=True, autoincrement=True)
    code = Column(String(64), unique=True, nullable=False, index=True)
    event_type = Column(String(16), nullable=False)
    title = Column(String(EVENT_TITLE_MAX_LENGTH), nullable=False)
    starts_at = Column(DateTime, nullable=False)  # naive UTC
    duration_minutes = Column(Integer, default=120, nullable=False)
    place = Column(Text, nullable=True)  # Strictly NULL for webinar; NOT NULL for meeting
    link = Column(Text, nullable=True)  # Strictly NOT NULL for webinar; nullable for meeting
    is_active = Column(Boolean, default=False, nullable=False)
    is_archived = Column(Boolean, default=False, nullable=False)
    archived_at = Column(DateTime, nullable=True)
    schedule_revision = Column(Integer, default=1, nullable=False)
    content_version = Column(Integer, default=1, nullable=False)
    description = Column(Text, nullable=True)
    media_order = Column(String(16), default='media_top', nullable=False)
    media_mode = Column(String(16), default='legacy_auto', nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)

    steps = relationship("EventStep", back_populates="event")
    registrations = relationship("EventRegistration", back_populates="event")
    deliveries = relationship("EventDelivery", back_populates="event")
    media = relationship("EventScenarioMedia", back_populates="event", cascade="all, delete-orphan", order_by="EventScenarioMedia.sort_order")

    @property
    def media_format(self) -> str:
        """Derive explicit media format from media_mode and media_order."""
        if self.media_mode == "caption":
            return "caption"
        if self.media_mode == "separate":
            return "separate_text_top" if self.media_order == "text_top" else "separate_media_top"
        return "legacy_auto"

    @validates("code")
    def _validate_code_immutable(self, key, value):
        current = getattr(self, "code", None)
        if current is not None and current != value:
            raise ValueError("EventScenario.code is immutable and cannot be changed")
        return value


class EventStep(Base):
    """Scheduled reminder chain step with signed offset from event start time."""

    __tablename__ = 'event_steps'
    __table_args__ = (
        CheckConstraint("step_version >= 1", name="ck_event_steps_step_version"),
        Index('ix_event_steps_execution_order', 'event_id', 'offset_minutes', 'sort_order', 'id'),
    )

    id = Column(Integer, primary_key=True, autoincrement=True)
    event_id = Column(Integer, ForeignKey('event_scenarios.id', ondelete='RESTRICT'), nullable=False, index=True)
    offset_minutes = Column(Integer, nullable=False)  # signed offset (e.g., -1440 = 24h before)
    message_text = Column(Text, nullable=False)
    step_version = Column(Integer, default=1, nullable=False)
    sort_order = Column(Integer, default=0, nullable=False)
    is_archived = Column(Boolean, default=False, nullable=False)
    include_event_details = Column(Boolean, default=False, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)

    event = relationship("EventScenario", back_populates="steps")
    deliveries = relationship("EventDelivery", back_populates="step")


class EventRegistration(Base):
    """User registration record for an event scenario."""

    __tablename__ = 'event_registrations'
    __table_args__ = (
        UniqueConstraint('event_id', 'user_id', name='uq_event_registrations_event_user'),
        CheckConstraint("status IN ('started', 'cancelled')", name="ck_event_registrations_status"),
        CheckConstraint("registration_mode IN ('standard', 'urgent_late')", name="ck_event_registrations_mode"),
        CheckConstraint("generation >= 1", name="ck_event_registrations_generation"),
    )

    id = Column(Integer, primary_key=True, autoincrement=True)
    event_id = Column(Integer, ForeignKey('event_scenarios.id', ondelete='RESTRICT'), nullable=False, index=True)
    user_id = Column(BigInteger, ForeignKey('users.id', ondelete='RESTRICT'), nullable=False, index=True)
    status = Column(String(16), default='started', nullable=False)
    generation = Column(Integer, default=1, nullable=False)
    registration_mode = Column(String(16), default='standard', nullable=False)
    registered_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    cancelled_at = Column(DateTime, nullable=True)
    rejoined_at = Column(DateTime, nullable=True)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)

    event = relationship("EventScenario", back_populates="registrations")
    user = relationship("User")
    deliveries = relationship("EventDelivery", back_populates="registration")


class EventDelivery(Base):
    """Durable delivery record for event messages with retry index support."""

    __tablename__ = 'event_deliveries'
    __table_args__ = (
        UniqueConstraint('registration_id', 'step_id', 'retry_index', name='uq_event_delivery_scheduled'),
        Index(
            'uq_event_deliveries_parent_delivery_id',
            'parent_delivery_id',
            unique=True,
            sqlite_where=text("parent_delivery_id IS NOT NULL"),
            postgresql_where=text("parent_delivery_id IS NOT NULL"),
        ),
        CheckConstraint("message_kind IN ('scheduled_step', 'immediate_confirmation', 'immediate_live', 'reschedule_notice')", name="ck_event_deliveries_kind"),
        CheckConstraint("status IN ('pending', 'claimed', 'sending', 'sent', 'skipped', 'blocked', 'failed', 'uncertain', 'resolved_sent', 'resolved_skipped')", name="ck_event_deliveries_status"),
        CheckConstraint(
            "((message_kind = 'scheduled_step' AND step_id IS NOT NULL) "
            "OR (message_kind IN ('immediate_confirmation', 'immediate_live', 'reschedule_notice') AND step_id IS NULL))",
            name="ck_event_deliveries_step_kind",
        ),
        CheckConstraint("platform IN ('telegram', 'max')", name="ck_event_deliveries_platform"),
        CheckConstraint("retry_index >= 0", name="ck_event_deliveries_retry_index"),
        CheckConstraint("registration_generation >= 1", name="ck_event_deliveries_reg_gen"),
        CheckConstraint("attempt_count >= 0", name="ck_event_deliveries_attempt_count"),
        CheckConstraint("content_version_snapshot >= 1", name="ck_event_deliveries_content_version"),
        Index('ix_event_deliveries_poll', 'status', 'next_attempt_at', 'due_at'),
    )

    id = Column(Integer, primary_key=True, autoincrement=True)
    event_id = Column(Integer, ForeignKey('event_scenarios.id', ondelete='RESTRICT'), nullable=False, index=True)
    user_id = Column(BigInteger, ForeignKey('users.id', ondelete='RESTRICT'), nullable=False, index=True)
    registration_id = Column(Integer, ForeignKey('event_registrations.id', ondelete='RESTRICT'), nullable=False, index=True)
    step_id = Column(Integer, ForeignKey('event_steps.id', ondelete='RESTRICT'), nullable=True, index=True)
    retry_index = Column(Integer, default=0, nullable=False)
    parent_delivery_id = Column(Integer, ForeignKey('event_deliveries.id', ondelete='RESTRICT'), nullable=True)
    message_kind = Column(String(32), nullable=False)
    delivery_key = Column(String(128), unique=True, nullable=False, index=True)
    due_at = Column(DateTime, nullable=False, index=True)
    next_attempt_at = Column(DateTime, nullable=False, index=True)
    expires_at = Column(DateTime, nullable=True)
    schedule_revision = Column(Integer, default=1, nullable=False)
    registration_generation = Column(Integer, default=1, nullable=False)
    platform = Column(String(16), nullable=False)  # 'telegram' | 'max'
    status = Column(String(16), default='pending', nullable=False)
    skip_reason = Column(String(32), nullable=True)
    claim_token = Column(String(64), nullable=True)
    claimed_at = Column(DateTime, nullable=True)
    lease_until = Column(DateTime, nullable=True)
    send_started_at = Column(DateTime, nullable=True)
    sent_at = Column(DateTime, nullable=True)
    finished_at = Column(DateTime, nullable=True)
    attempt_count = Column(Integer, default=0, nullable=False)
    last_error = Column(Text, nullable=True)
    external_message_id = Column(String(128), nullable=True)
    rendered_text_snapshot = Column(Text, nullable=True)
    template_text_snapshot = Column(Text, nullable=True)
    content_version_snapshot = Column(Integer, default=1, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)

    event = relationship("EventScenario", back_populates="deliveries")
    user = relationship("User")
    registration = relationship("EventRegistration", back_populates="deliveries")
    step = relationship("EventStep", back_populates="deliveries")
    parent_delivery = relationship("EventDelivery", remote_side=[id])
    resolutions = relationship("EventDeliveryResolution", back_populates="delivery")
    parts = relationship("EventDeliveryPart", back_populates="delivery", cascade="all, delete-orphan", order_by="EventDeliveryPart.part_index")


class EventScenarioMedia(Base):
    __tablename__ = 'event_scenario_media'
    __table_args__ = (
        CheckConstraint("file_type IN ('photo', 'video')", name="ck_event_scenario_media_type"),
        CheckConstraint("sort_order >= 0", name="ck_event_scenario_media_order"),
        UniqueConstraint('event_id', 'sort_order', name='uq_event_scenario_media_order'),
        Index('ix_event_scenario_media_event_order', 'event_id', 'sort_order'),
    )

    id = Column(Integer, primary_key=True, autoincrement=True)
    event_id = Column(Integer, ForeignKey('event_scenarios.id', ondelete='RESTRICT'), nullable=False, index=True)
    file_type = Column(String(16), nullable=False)
    file_id = Column(String(512), nullable=False)
    max_token = Column(String(512), nullable=True)
    source_platform = Column(String(16), nullable=True)
    source_file_id = Column(String(512), nullable=True)
    sort_order = Column(Integer, default=0, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)

    event = relationship("EventScenario", back_populates="media")


class EventDeliveryPart(Base):
    __tablename__ = 'event_delivery_parts'
    __table_args__ = (
        UniqueConstraint('delivery_id', 'part_index', name='uq_event_delivery_part_index'),
        CheckConstraint("part_kind IN ('media', 'text', 'control')", name='ck_event_delivery_part_kind'),
        CheckConstraint("status IN ('pending', 'sending', 'sent', 'skipped', 'uncertain', 'resolved_sent', 'resolved_skipped', 'failed')", name='ck_event_delivery_part_status'),
        CheckConstraint("part_index >= 0", name='ck_event_delivery_part_order'),
        CheckConstraint("attempt_count >= 0", name='ck_event_delivery_part_attempt_count'),
        Index('ix_event_delivery_parts_poll', 'status', 'next_attempt_at'),
    )

    id = Column(Integer, primary_key=True, autoincrement=True)
    delivery_id = Column(Integer, ForeignKey('event_deliveries.id', ondelete='RESTRICT'), nullable=False, index=True)
    part_index = Column(Integer, nullable=False)
    part_kind = Column(String(16), nullable=False)
    payload_json = Column(Text, nullable=False)
    content_version = Column(Integer, nullable=False)
    status = Column(String(24), default='pending', nullable=False)
    attempt_count = Column(Integer, default=0, nullable=False)
    claim_token = Column(String(64), nullable=True)
    lease_until = Column(DateTime, nullable=True)
    send_started_at = Column(DateTime, nullable=True)
    sent_at = Column(DateTime, nullable=True)
    finished_at = Column(DateTime, nullable=True)
    external_message_id = Column(String(128), nullable=True)
    last_error = Column(Text, nullable=True)
    next_attempt_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)

    delivery = relationship("EventDelivery", back_populates="parts")


class EventDeliveryResolution(Base):
    """Audit log of administrative resolutions for uncertain or manual event deliveries."""

    __tablename__ = 'event_delivery_resolutions'
    __table_args__ = (
        CheckConstraint("resolution_type IN ('force_retry', 'mark_skipped', 'mark_sent')", name="ck_event_delivery_resolution_type"),
    )

    id = Column(Integer, primary_key=True, autoincrement=True)
    delivery_id = Column(Integer, ForeignKey('event_deliveries.id', ondelete='RESTRICT'), nullable=False, index=True)
    admin_id = Column(BigInteger, nullable=False)
    resolution_type = Column(String(32), nullable=False)
    resolution_reason = Column(Text, nullable=False)
    resolved_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    delivery = relationship("EventDelivery", back_populates="resolutions")


async def sync_deep_link_namespace(session: AsyncSession) -> None:
    """Синхронизирует системные коды и ключи контента с deep_link_namespace."""
    from sqlalchemy import select

    system_entries = [
        {"code": "sub", "kind": "system", "reference_id": None},
        {"code": "ref", "kind": "system", "reference_id": None},
        {"code": "test", "kind": "system", "reference_id": None},
        {"code": "admin", "kind": "system", "reference_id": None},
        {"code": "promo", "kind": "system", "reference_id": None},
        {"code": "start_message", "kind": "system", "reference_id": "content"},
        {"code": "menu", "kind": "system", "reference_id": "content"},
    ]

    for item in system_entries:
        existing = await session.get(DeepLinkNamespace, item["code"])
        if not existing:
            session.add(DeepLinkNamespace(
                code=item["code"],
                kind=item["kind"],
                reference_id=item["reference_id"],
            ))

    content_rows = (await session.execute(select(Content.key))).scalars().all()
    for raw_key in content_rows:
        if raw_key:
            norm_code = str(raw_key).strip().lower()
            existing = await session.get(DeepLinkNamespace, norm_code)
            if not existing:
                session.add(DeepLinkNamespace(
                    code=norm_code,
                    kind="content",
                    reference_id=str(raw_key),
                ))

    await session.commit()


async def reserve_start_code(
    session: AsyncSession,
    code: str,
    kind: str,
    reference_id: str | None = None,
) -> None:
    """Резервирует стартовый код в таблице deep_link_namespace с защитой от race condition."""
    if kind not in ("event", "content", "system"):
        raise ValueError(f"Недопустимый kind '{kind}' (ожидается 'event', 'content' или 'system')")
    norm_code = code.strip().lower()
    if kind == "event" and not re.match(r"^[a-z0-9_-]{3,64}$", norm_code):
        raise ValueError("Недопустимый формат кода события (3-64 символа, a-z, 0-9, _, -)")
    if not norm_code:
        raise ValueError("Код не может быть пустым")
    if norm_code in {"sub", "ref", "test", "menu", "start_message", "admin", "promo"} or \
       any(norm_code.startswith(p) for p in ("topic_", "ref_", "ev_", "admin_")):
        raise ValueError("Код зарезервирован системой")

    async with session.begin_nested():
        try:
            session.add(DeepLinkNamespace(code=norm_code, kind=kind, reference_id=reference_id))
            await session.flush()
        except IntegrityError as exc:
            raise ValueError(f"Код '{norm_code}' уже занят в пространстве start-кодов") from exc


class DeliveryRetryError(ValueError):
    """Raised when a manual force-retry cannot be created or already exists."""
    pass


async def create_event_delivery_force_retry(
    session: AsyncSession,
    delivery_id: int,
    admin_id: int,
    resolution_reason: str,
    *,
    raise_on_duplicate: bool = False,
) -> tuple[EventDelivery, bool]:
    """
    Creates an administrative force_retry for an uncertain delivery.

    Contract:
    - Target delivery must be strictly in 'uncertain' status (status 'failed' is terminal and rejected).
    - At most one immediate retry-child per parent delivery (enforced in DB via
      partial unique index on parent_delivery_id).
    - Repeated force_retry of the same parent delivery is idempotently rejected:
      if raise_on_duplicate=False, returns (existing_child, False);
      if raise_on_duplicate=True, raises DeliveryRetryError.
    - If a retry-child itself becomes uncertain, a new retry can be
      created referencing that child as parent.
    - retry_index increments monotonically along the chain (parent.retry_index + 1).
    - A retry on the same content/schedule preserves the parent's expiry; a retry after a content or schedule change uses the current event window and rebuilds all parts.
    - Writes an audit log record into event_delivery_resolutions.
    """
    from sqlalchemy import select
    bind = session.get_bind()
    dialect_name = getattr(getattr(bind, "dialect", None), "name", "")
    is_postgres = dialect_name == "postgresql"

    parent_stmt = select(EventDelivery).where(EventDelivery.id == delivery_id)
    if is_postgres:
        parent_stmt = parent_stmt.with_for_update()
    parent = await session.scalar(parent_stmt)
    if not parent:
        raise ValueError(f"Event delivery {delivery_id} not found")

    scenario = await session.get(EventScenario, parent.event_id)
    if not scenario:
        raise ValueError(f"Event scenario {parent.event_id} not found")

    if parent.status != "uncertain":
        raise ValueError(
            f"Delivery {delivery_id} with status '{parent.status}' cannot be force-retried "
            "(expected 'uncertain')"
        )

    # Check if a direct retry-child already exists for this parent
    existing_stmt = select(EventDelivery).where(EventDelivery.parent_delivery_id == parent.id)
    if is_postgres:
        existing_stmt = existing_stmt.with_for_update()
    existing_child = (await session.execute(existing_stmt)).scalars().first()
    if existing_child is not None:
        if raise_on_duplicate:
            raise DeliveryRetryError(
                f"Parent delivery {delivery_id} already has a retry-child delivery {existing_child.id}"
            )
        return existing_child, False

    resolution = EventDeliveryResolution(
        delivery_id=parent.id,
        admin_id=admin_id,
        resolution_type="force_retry",
        resolution_reason=resolution_reason,
    )
    session.add(resolution)
    await session.flush()

    new_retry_index = parent.retry_index + 1
    content_changed = parent.content_version_snapshot != scenario.content_version
    if parent.step_id is not None:
        new_delivery_key = (
            f"ev:{parent.event_id}:reg:{parent.registration_id}:step:{parent.step_id}:"
            f"r{new_retry_index}:p{parent.id}:res:{resolution.id}"
        )
    else:
        new_delivery_key = (
            f"ev:{parent.event_id}:reg:{parent.registration_id}:kind:{parent.message_kind}:"
            f"r{new_retry_index}:p{parent.id}:res:{resolution.id}"
        )

    now = datetime.utcnow()
    schedule_changed = parent.schedule_revision != scenario.schedule_revision
    fresh_sequence = content_changed or schedule_changed
    current_expiry = None
    if parent.message_kind in ("immediate_confirmation", "immediate_live", "reschedule_notice"):
        current_expiry = scenario.starts_at + timedelta(minutes=scenario.duration_minutes)
    child_delivery = EventDelivery(
        event_id=parent.event_id,
        user_id=parent.user_id,
        registration_id=parent.registration_id,
        step_id=parent.step_id,
        retry_index=new_retry_index,
        parent_delivery_id=parent.id,
        message_kind=parent.message_kind,
        delivery_key=new_delivery_key,
        due_at=now,
        next_attempt_at=now,
        expires_at=current_expiry if fresh_sequence else parent.expires_at,
        schedule_revision=scenario.schedule_revision if fresh_sequence else parent.schedule_revision,
        registration_generation=parent.registration_generation,
        platform=parent.platform,
        status="pending",
        rendered_text_snapshot=None if fresh_sequence else parent.rendered_text_snapshot,
        template_text_snapshot=None if fresh_sequence else parent.template_text_snapshot,
        content_version_snapshot=scenario.content_version if fresh_sequence else parent.content_version_snapshot,
    )
    session.add(child_delivery)
    try:
        await session.flush()
    except IntegrityError:
        # Concurrent transaction created the child
        existing_child = (
            await session.execute(
                select(EventDelivery).where(EventDelivery.parent_delivery_id == parent.id)
            )
        ).scalars().first()
        if existing_child is not None:
            if raise_on_duplicate:
                raise DeliveryRetryError(
                    f"Parent delivery {delivery_id} already has a retry-child delivery {existing_child.id}"
                )
            return existing_child, False
        raise

    if not fresh_sequence:
        parent_parts = (
            await session.execute(
                select(EventDeliveryPart)
                .where(EventDeliveryPart.delivery_id == parent.id)
                .order_by(EventDeliveryPart.part_index.asc())
            )
        ).scalars().all()
        for parent_part in parent_parts:
            session.add(EventDeliveryPart(
                delivery_id=child_delivery.id,
                part_index=parent_part.part_index,
                part_kind=parent_part.part_kind,
                payload_json=parent_part.payload_json,
                content_version=parent_part.content_version,
                status="sent" if parent_part.status in {"sent", "resolved_sent"} else "pending",
                attempt_count=0,
                next_attempt_at=now,
                external_message_id=parent_part.external_message_id if parent_part.status in {"sent", "resolved_sent"} else None,
                sent_at=parent_part.sent_at if parent_part.status in {"sent", "resolved_sent"} else None,
            ))
    await session.flush()

    return child_delivery, True


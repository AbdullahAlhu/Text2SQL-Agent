"""Build our bilingual (English/Arabic) multi-table training and validation set.

Nine small databases in different domains are generated, none of them HR.
Seven are used for training and two (logistics, film) only for validation,
so model selection is done on schemas the model has never seen.
Every query is executed and its result is saved with the question.
"""
from __future__ import annotations

import argparse
import json
import random
import sqlite3
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Callable

FIRST = ["Omar", "Lina", "Majed", "Noura", "Sami", "Rana", "Tariq", "Hala", "Bilal", "Maha",
         "Nasser", "Joud", "Waleed", "Amal", "Ziyad", "Lama", "Hamad", "Rawan", "Adel", "Nada",
         "Karim", "Salma", "Fares", "Dima", "Hisham", "Najla", "Rayan", "Shahad", "Talal", "Wafa",
         "Mark", "Emma", "Liam", "Sofia", "Noah", "Grace", "Ethan", "Chloe", "Ryan", "Nora"]
LAST = ["Haddad", "Qasim", "Nasser", "Saleh", "Otaibi", "Harbi", "Shammari", "Ghamdi", "Zahrani",
        "Dosari", "Mutairi", "Anazi", "Juhani", "Subaie", "Rashid", "Hamdan", "Khoury", "Azmi",
        "Smith", "Brown", "Clark", "Lewis", "Walker", "Young", "Turner", "Parker"]


@dataclass
class Domain:
    name: str
    split: str
    # parent table (like a branch/unit)
    par: str; par_id: str; par_name: str; par_extra: str
    par_values: list[tuple[str, str, str]]  # (english name, arabic name, extra value)
    # entity (person) table
    ent: str; ent_id: str; ent_names: list[str]; ent_email: str; ent_cat: str
    ent_cat_values: list[str]; ent_date: str; ent_num: str; ent_num_range: tuple[int, int]
    ent_self: str | None
    # item table
    item: str; item_id: str; item_name: str; item_date: str; item_num: str
    item_num_range: tuple[int, int]; item_values: list[tuple[str, str]]
    # link table
    link: str; link_role: str; link_role_values: list[str]; link_num: str; link_num_range: tuple[int, int]
    distractor: str
    a: dict[str, str]  # aliases e/p/i/l
    en: dict[str, str]
    ar: dict[str, str]
    email_domain: str = "mail.test"
    rows: dict[str, list[tuple]] = field(default_factory=dict)


def make_domains() -> list[Domain]:
    return [
        Domain(
            "university", "train", "faculties", "faculty_id", "faculty_name", "building",
            [("Science", "العلوم", "B1"), ("Engineering Sciences", "العلوم الهندسية", "B2"), ("Business", "إدارة الأعمال", "B3"),
             ("Medicine", "الطب", "B4"), ("Arts", "الآداب", "B5")],
            "students", "student_id", ["first_name", "last_name"], "email", "major",
            ["Physics", "Chemistry", "Finance", "Marketing", "Nursing", "History", "Data Science"],
            "enrollment_date", "tuition_fee", (8000, 30000), None,
            "courses", "course_id", "course_title", "start_date", "seat_capacity", (20, 200),
            [("Linear Algebra", "الجبر الخطي"), ("Organic Chemistry", "الكيمياء العضوية"), ("Microeconomics", "الاقتصاد الجزئي"),
             ("Anatomy", "علم التشريح"), ("Arabic Poetry", "الشعر العربي"), ("Machine Learning", "تعلم الآلة"),
             ("Accounting", "المحاسبة"), ("Statistics", "الإحصاء")],
            "enrollments", "status", ["active", "completed", "withdrawn"], "attended_hours", (4, 60),
            "CREATE TABLE IF NOT EXISTS campus_events (\n    event_id INTEGER PRIMARY KEY,\n    title TEXT NOT NULL,\n    event_date TEXT NOT NULL\n);",
            {"e": "s", "p": "f", "i": "c", "l": "en"},
            {"ent_sg": "student", "ent_pl": "students", "par_sg": "faculty", "par_pl": "faculties",
             "item_sg": "course", "item_pl": "courses", "num": "tuition fee", "date": "enrollment date",
             "date_verb": "enrolled", "cat": "major", "link_num": "attended hours", "role": "status",
             "item_num": "seat capacity", "item_date": "start date", "self": "", "extra": "building", "link_verb": "enrolled in"},
            {"ent_sg": "طالب", "ent_pl": "الطلاب", "ent_def": "الطالب", "par_sg": "كلية", "par_pl": "الكليات", "par_def": "الكلية",
             "item_sg": "مقرر", "item_pl": "المقررات", "item_def": "المقرر", "num": "رسوم الدراسة", "date": "تاريخ الالتحاق",
             "date_verb": "التحقوا", "cat": "التخصص", "link_num": "ساعات الحضور", "role": "الحالة",
             "item_num": "السعة", "item_date": "تاريخ البدء", "self": "", "extra": "المبنى", "link_verb": "المسجلين في"},
            "uni.test"),
        Domain(
            "hospital", "train", "wards", "ward_id", "ward_name", "floor_label",
            [("Cardiology", "أمراض القلب", "F1"), ("Pediatrics", "طب الأطفال", "F2"), ("Oncology", "الأورام", "F3"),
             ("Emergency", "الطوارئ", "G"), ("Neurology", "الأعصاب", "F4")],
            "doctors", "doctor_id", ["first_name", "last_name"], "email", "specialty",
            ["Surgeon", "Resident", "Consultant", "Radiologist", "Anesthetist"],
            "joined_on", "consultation_fee", (200, 1500), "supervisor_id",
            "studies", "study_id", "study_title", "launch_date", "grant_amount", (20000, 400000),
            [("Heart Failure Trial", "تجربة فشل القلب"), ("Child Asthma Survey", "مسح ربو الأطفال"), ("Stroke Registry", "سجل الجلطات"),
             ("Sepsis Protocol", "بروتوكول الإنتان"), ("Tumor Imaging", "تصوير الأورام"), ("Sleep Study", "دراسة النوم")],
            "study_members", "member_role", ["lead", "investigator", "reviewer"], "weekly_hours", (2, 30),
            "CREATE TABLE IF NOT EXISTS equipment (\n    equipment_id INTEGER PRIMARY KEY,\n    label TEXT NOT NULL,\n    purchase_cost REAL NOT NULL\n);",
            {"e": "doc", "p": "w", "i": "st", "l": "sm"},
            {"ent_sg": "doctor", "ent_pl": "doctors", "par_sg": "ward", "par_pl": "wards", "item_sg": "study", "item_pl": "studies",
             "num": "consultation fee", "date": "joining date", "date_verb": "joined", "cat": "specialty",
             "link_num": "weekly hours", "role": "member role", "item_num": "grant amount", "item_date": "launch date",
             "self": "supervisor", "extra": "floor", "link_verb": "working on"},
            {"ent_sg": "طبيب", "ent_pl": "الأطباء", "ent_def": "الطبيب", "par_sg": "قسم", "par_pl": "الأقسام", "par_def": "القسم",
             "item_sg": "دراسة", "item_pl": "الدراسات", "item_def": "الدراسة", "num": "رسوم الاستشارة", "date": "تاريخ الانضمام",
             "date_verb": "انضموا", "cat": "التخصص", "link_num": "الساعات الأسبوعية", "role": "الدور",
             "item_num": "قيمة المنحة", "item_date": "تاريخ الإطلاق", "self": "المشرف", "extra": "الطابق", "link_verb": "المشاركين في"},
            "clinic.test"),
        Domain(
            "retail", "train", "stores", "store_id", "store_name", "city",
            [("Downtown", "وسط المدينة", "Riyadh"), ("Harbor", "الميناء", "Jeddah"), ("Airport", "المطار", "Dammam"),
             ("Mall East", "المجمع الشرقي", "Riyadh"), ("Old Town", "البلدة القديمة", "Abha")],
            "customers", "customer_id", ["full_name"], "email", "membership_level",
            ["gold", "silver", "bronze", "platinum"], "signup_date", "credit_limit", (1000, 20000), "referred_by",
            "products", "product_id", "product_name", "launch_date", "unit_price", (5, 900),
            [("Coffee Maker", "صانعة القهوة"), ("Desk Lamp", "مصباح المكتب"), ("Running Shoes", "حذاء الجري"),
             ("Backpack", "حقيبة الظهر"), ("Smart Watch", "الساعة الذكية"), ("Water Bottle", "قارورة الماء"), ("Headphones", "السماعات")],
            "purchases", "payment_method", ["card", "cash", "voucher"], "quantity", (1, 12),
            "CREATE TABLE IF NOT EXISTS suppliers (\n    supplier_id INTEGER PRIMARY KEY,\n    supplier_name TEXT NOT NULL,\n    country TEXT\n);",
            {"e": "cu", "p": "sh", "i": "pr", "l": "pu"},
            {"ent_sg": "customer", "ent_pl": "customers", "par_sg": "store", "par_pl": "stores", "item_sg": "product", "item_pl": "products",
             "num": "credit limit", "date": "signup date", "date_verb": "signed up", "cat": "membership level",
             "link_num": "quantity", "role": "payment method", "item_num": "unit price", "item_date": "launch date",
             "self": "referrer", "extra": "city", "link_verb": "who bought"},
            {"ent_sg": "عميل", "ent_pl": "العملاء", "ent_def": "العميل", "par_sg": "فرع", "par_pl": "الفروع", "par_def": "الفرع",
             "item_sg": "منتج", "item_pl": "المنتجات", "item_def": "المنتج", "num": "الحد الائتماني", "date": "تاريخ التسجيل",
             "date_verb": "سجلوا", "cat": "مستوى العضوية", "link_num": "الكمية", "role": "طريقة الدفع",
             "item_num": "سعر الوحدة", "item_date": "تاريخ الإطلاق", "self": "المُحيل", "extra": "المدينة", "link_verb": "الذين اشتروا"},
            "shop.test"),
        Domain(
            "library", "train", "branches", "branch_id", "branch_name", "district",
            [("Central", "المركزي", "Olaya"), ("North", "الشمالي", "Nakheel"), ("Riverside", "ضفة النهر", "Wadi"),
             ("Garden", "الحديقة", "Rawdah")],
            "members", "member_id", ["first_name", "last_name"], "email", "membership_type",
            ["student", "adult", "senior", "family"], "joined_on", "fines_due", (0, 500), None,
            "books", "book_id", "title", "published_date", "page_count", (80, 900),
            [("Desert Stars", "نجوم الصحراء"), ("The Silent Sea", "البحر الصامت"), ("City of Lamps", "مدينة المصابيح"),
             ("Ocean Notes", "ملاحظات المحيط"), ("Mountain Road", "طريق الجبل"), ("Paper Birds", "طيور الورق"), ("Lost Maps", "الخرائط المفقودة")],
            "loans", "loan_status", ["returned", "borrowed", "late"], "days_borrowed", (1, 45),
            "CREATE TABLE IF NOT EXISTS reading_rooms (\n    room_id INTEGER PRIMARY KEY,\n    room_label TEXT NOT NULL,\n    seats INTEGER\n);",
            {"e": "m", "p": "b", "i": "bk", "l": "ln"},
            {"ent_sg": "member", "ent_pl": "members", "par_sg": "branch", "par_pl": "branches", "item_sg": "book", "item_pl": "books",
             "num": "fines due", "date": "joining date", "date_verb": "joined", "cat": "membership type",
             "link_num": "days borrowed", "role": "loan status", "item_num": "page count", "item_date": "publication date",
             "self": "", "extra": "district", "link_verb": "who borrowed"},
            {"ent_sg": "عضو", "ent_pl": "الأعضاء", "ent_def": "العضو", "par_sg": "فرع", "par_pl": "الفروع", "par_def": "الفرع",
             "item_sg": "كتاب", "item_pl": "الكتب", "item_def": "الكتاب", "num": "الغرامات المستحقة", "date": "تاريخ الانضمام",
             "date_verb": "انضموا", "cat": "نوع العضوية", "link_num": "أيام الاستعارة", "role": "حالة الإعارة",
             "item_num": "عدد الصفحات", "item_date": "تاريخ النشر", "self": "", "extra": "الحي", "link_verb": "الذين استعاروا"},
            "books.test"),
        Domain(
            "sports", "train", "clubs", "club_id", "club_name", "home_city",
            [("Falcons", "الصقور", "Riyadh"), ("Waves", "الأمواج", "Jeddah"), ("Lions", "الأسود", "Taif"),
             ("Stars", "النجوم", "Khobar"), ("Eagles", "النسور", "Madinah")],
            "players", "player_id", ["first_name", "last_name"], "email", "position",
            ["goalkeeper", "defender", "midfielder", "forward"], "debut_date", "market_value", (50000, 2000000), "captain_id",
            "tournaments", "tournament_id", "tournament_name", "start_date", "prize_pool", (100000, 5000000),
            [("Winter Cup", "كأس الشتاء"), ("Coastal League", "دوري الساحل"), ("Golden Shield", "الدرع الذهبي"),
             ("Youth Trophy", "كأس الشباب"), ("Desert Classic", "كلاسيكو الصحراء"), ("Champions Series", "سلسلة الأبطال")],
            "participations", "squad_role", ["starter", "substitute", "reserve"], "minutes_played", (10, 900),
            "CREATE TABLE IF NOT EXISTS stadiums (\n    stadium_id INTEGER PRIMARY KEY,\n    stadium_name TEXT NOT NULL,\n    capacity INTEGER\n);",
            {"e": "pl", "p": "cl", "i": "t", "l": "pa"},
            {"ent_sg": "player", "ent_pl": "players", "par_sg": "club", "par_pl": "clubs", "item_sg": "tournament", "item_pl": "tournaments",
             "num": "market value", "date": "debut date", "date_verb": "debuted", "cat": "position",
             "link_num": "minutes played", "role": "squad role", "item_num": "prize pool", "item_date": "start date",
             "self": "captain", "extra": "home city", "link_verb": "who played in"},
            {"ent_sg": "لاعب", "ent_pl": "اللاعبين", "ent_def": "اللاعب", "par_sg": "نادٍ", "par_pl": "الأندية", "par_def": "النادي",
             "item_sg": "بطولة", "item_pl": "البطولات", "item_def": "البطولة", "num": "القيمة السوقية", "date": "تاريخ الظهور الأول",
             "date_verb": "ظهروا لأول مرة", "cat": "المركز", "link_num": "دقائق اللعب", "role": "دور اللاعب",
             "item_num": "مجموع الجوائز", "item_date": "تاريخ البدء", "self": "القائد", "extra": "المدينة", "link_verb": "الذين شاركوا في"},
            "club.test"),
        Domain(
            "airline", "train", "hubs", "hub_id", "hub_name", "country",
            [("North Hub", "المحور الشمالي", "Saudi Arabia"), ("Gulf Hub", "محور الخليج", "UAE"), ("Red Sea Hub", "محور البحر الأحمر", "Egypt"),
             ("Levant Hub", "محور الشام", "Jordan")],
            "pilots", "pilot_id", ["first_name", "last_name"], "email", "license_class",
            ["ATPL", "CPL", "MPL"], "certified_on", "flight_allowance", (3000, 18000), "mentor_id",
            "routes", "route_id", "route_code", "opened_on", "distance_km", (300, 9000),
            [("RUH-JED", "الرياض-جدة"), ("DXB-CAI", "دبي-القاهرة"), ("AMM-RUH", "عمّان-الرياض"), ("JED-IST", "جدة-إسطنبول"),
             ("DMM-LHR", "الدمام-لندن"), ("CAI-AMM", "القاهرة-عمّان")],
            "route_assignments", "seat_role", ["captain", "first officer"], "flown_hours", (5, 300),
            "CREATE TABLE IF NOT EXISTS aircraft (\n    aircraft_id INTEGER PRIMARY KEY,\n    model TEXT NOT NULL,\n    seats INTEGER\n);",
            {"e": "pi", "p": "h", "i": "r", "l": "ra"},
            {"ent_sg": "pilot", "ent_pl": "pilots", "par_sg": "hub", "par_pl": "hubs", "item_sg": "route", "item_pl": "routes",
             "num": "flight allowance", "date": "certification date", "date_verb": "were certified", "cat": "license class",
             "link_num": "flown hours", "role": "seat role", "item_num": "distance", "item_date": "opening date",
             "self": "mentor", "extra": "country", "link_verb": "assigned to"},
            {"ent_sg": "طيار", "ent_pl": "الطيارين", "ent_def": "الطيار", "par_sg": "مركز", "par_pl": "المراكز", "par_def": "المركز",
             "item_sg": "مسار", "item_pl": "المسارات", "item_def": "المسار", "num": "بدل الطيران", "date": "تاريخ الترخيص",
             "date_verb": "حصلوا على الترخيص", "cat": "فئة الرخصة", "link_num": "ساعات الطيران", "role": "دور المقعد",
             "item_num": "المسافة", "item_date": "تاريخ الافتتاح", "self": "الموجّه", "extra": "الدولة", "link_verb": "المكلفين بـ"},
            "air.test"),
        Domain(
            "restaurant", "train", "outlets", "outlet_id", "outlet_name", "city",
            [("Corniche", "الكورنيش", "Jeddah"), ("King Road", "طريق الملك", "Riyadh"), ("Marina", "المارينا", "Khobar"),
             ("Old Souq", "السوق القديم", "Taif")],
            "chefs", "chef_id", ["full_name"], "email", "cuisine",
            ["Italian", "Lebanese", "Indian", "Japanese", "Saudi"], "started_on", "monthly_wage", (4000, 16000), "head_chef_id",
            "dishes", "dish_id", "dish_name", "added_on", "price", (15, 180),
            [("Kabsa", "الكبسة"), ("Margherita", "مارغريتا"), ("Ramen", "رامن"), ("Hummus Plate", "طبق الحمص"),
             ("Butter Chicken", "دجاج بالزبدة"), ("Saleeg", "السليق"), ("Sushi Set", "طقم السوشي")],
            "dish_assignments", "prep_role", ["lead", "assistant"], "prep_minutes", (5, 90),
            "CREATE TABLE IF NOT EXISTS ingredients (\n    ingredient_id INTEGER PRIMARY KEY,\n    ingredient_name TEXT NOT NULL,\n    unit_cost REAL\n);",
            {"e": "ch", "p": "o", "i": "di", "l": "da"},
            {"ent_sg": "chef", "ent_pl": "chefs", "par_sg": "outlet", "par_pl": "outlets", "item_sg": "dish", "item_pl": "dishes",
             "num": "monthly wage", "date": "start date", "date_verb": "started", "cat": "cuisine",
             "link_num": "prep minutes", "role": "prep role", "item_num": "price", "item_date": "date added",
             "self": "head chef", "extra": "city", "link_verb": "assigned to"},
            {"ent_sg": "طاهٍ", "ent_pl": "الطهاة", "ent_def": "الطاهي", "par_sg": "فرع", "par_pl": "الفروع", "par_def": "الفرع",
             "item_sg": "طبق", "item_pl": "الأطباق", "item_def": "الطبق", "num": "الأجر الشهري", "date": "تاريخ البدء",
             "date_verb": "بدأوا العمل", "cat": "المطبخ", "link_num": "دقائق التحضير", "role": "دور التحضير",
             "item_num": "السعر", "item_date": "تاريخ الإضافة", "self": "رئيس الطهاة", "extra": "المدينة", "link_verb": "المكلفين بـ"},
            "food.test"),
        # ---- held-out validation domains (never trained on) ----
        Domain(
            "logistics", "validation", "warehouses", "warehouse_id", "warehouse_name", "region",
            [("Central Depot", "المستودع المركزي", "Central"), ("Port Yard", "ساحة الميناء", "West"), ("Desert Point", "نقطة الصحراء", "East"),
             ("Hill Store", "مخزن التل", "South")],
            "drivers", "driver_id", ["first_name", "last_name"], "email", "vehicle_type",
            ["van", "truck", "trailer", "motorbike"], "licensed_on", "daily_rate", (150, 900), "supervisor_id",
            "shipments", "shipment_id", "shipment_code", "dispatch_date", "cargo_value", (5000, 250000),
            [("SHP-100", "SHP-100"), ("SHP-205", "SHP-205"), ("SHP-310", "SHP-310"), ("SHP-415", "SHP-415"),
             ("SHP-520", "SHP-520"), ("SHP-625", "SHP-625")],
            "deliveries", "delivery_role", ["primary", "backup"], "driven_hours", (1, 40),
            "CREATE TABLE IF NOT EXISTS fuel_logs (\n    log_id INTEGER PRIMARY KEY,\n    litres REAL NOT NULL,\n    logged_at TEXT\n);",
            {"e": "dr", "p": "wh", "i": "sp", "l": "dl"},
            {"ent_sg": "driver", "ent_pl": "drivers", "par_sg": "warehouse", "par_pl": "warehouses", "item_sg": "shipment",
             "item_pl": "shipments", "num": "daily rate", "date": "licence date", "date_verb": "were licensed", "cat": "vehicle type",
             "link_num": "driven hours", "role": "delivery role", "item_num": "cargo value", "item_date": "dispatch date",
             "self": "supervisor", "extra": "region", "link_verb": "assigned to"},
            {"ent_sg": "سائق", "ent_pl": "السائقين", "ent_def": "السائق", "par_sg": "مستودع", "par_pl": "المستودعات", "par_def": "المستودع",
             "item_sg": "شحنة", "item_pl": "الشحنات", "item_def": "الشحنة", "num": "الأجر اليومي", "date": "تاريخ الرخصة",
             "date_verb": "حصلوا على الرخصة", "cat": "نوع المركبة", "link_num": "ساعات القيادة", "role": "دور التوصيل",
             "item_num": "قيمة الحمولة", "item_date": "تاريخ الإرسال", "self": "المشرف", "extra": "المنطقة", "link_verb": "المكلفين بـ"},
            "fleet.test"),
        Domain(
            "film", "validation", "studios", "studio_id", "studio_name", "city",
            [("Sunrise Pictures", "صن رايز للإنتاج", "Riyadh"), ("Blue Dune", "الكثيب الأزرق", "Jeddah"), ("Palm Films", "أفلام النخيل", "Dubai"),
             ("Nile Studio", "استوديو النيل", "Cairo")],
            "actors", "actor_id", ["full_name"], "email", "genre",
            ["drama", "comedy", "action", "documentary"], "debut_date", "fee", (10000, 400000), None,
            "films", "film_id", "film_title", "release_date", "production_budget", (200000, 9000000),
            [("Night Caravan", "قافلة الليل"), ("Salt and Sand", "ملح ورمل"), ("Last Ferry", "العبّارة الأخيرة"),
             ("Glass Tower", "البرج الزجاجي"), ("Falcon Hunt", "صيد الصقور"), ("Quiet Oasis", "الواحة الهادئة")],
            "castings", "character_role", ["lead", "supporting", "cameo"], "screen_minutes", (2, 120),
            "CREATE TABLE IF NOT EXISTS festivals (\n    festival_id INTEGER PRIMARY KEY,\n    festival_name TEXT NOT NULL,\n    held_on TEXT\n);",
            {"e": "ac", "p": "su", "i": "fm", "l": "ca"},
            {"ent_sg": "actor", "ent_pl": "actors", "par_sg": "studio", "par_pl": "studios", "item_sg": "film", "item_pl": "films",
             "num": "fee", "date": "debut date", "date_verb": "debuted", "cat": "genre",
             "link_num": "screen minutes", "role": "character role", "item_num": "production budget", "item_date": "release date",
             "self": "", "extra": "city", "link_verb": "cast in"},
            {"ent_sg": "ممثل", "ent_pl": "الممثلين", "ent_def": "الممثل", "par_sg": "استوديو", "par_pl": "الاستوديوهات", "par_def": "الاستوديو",
             "item_sg": "فيلم", "item_pl": "الأفلام", "item_def": "الفيلم", "num": "الأجر", "date": "تاريخ الظهور الأول",
             "date_verb": "ظهروا لأول مرة", "cat": "النوع الفني", "link_num": "دقائق الظهور", "role": "نوع الدور",
             "item_num": "ميزانية الإنتاج", "item_date": "تاريخ العرض", "self": "", "extra": "المدينة", "link_verb": "المشاركين في"},
            "film.test"),
    ]


# --------------------------------------------------------------------------- database

def schema_ddl(d: Domain) -> str:
    name_cols = "\n".join(f"    {c} TEXT NOT NULL," for c in d.ent_names)
    self_col = f"\n    {d.ent_self} INTEGER REFERENCES {d.ent}({d.ent_id})," if d.ent_self else ""
    ent_cols = (
        f"CREATE TABLE IF NOT EXISTS {d.ent} (\n    {d.ent_id} INTEGER PRIMARY KEY,\n{name_cols}\n"
        f"    {d.ent_email} TEXT NOT NULL UNIQUE,\n    {d.par_id} INTEGER NOT NULL REFERENCES {d.par}({d.par_id}),\n"
        f"    {d.ent_cat} TEXT NOT NULL,\n    {d.ent_date} TEXT NOT NULL,\n    {d.ent_num} REAL NOT NULL CHECK ({d.ent_num} >= 0),"
        f"{self_col}"
    ).rstrip(",") + "\n);"
    return "\n".join([
        f"CREATE TABLE IF NOT EXISTS {d.par} (\n    {d.par_id} INTEGER PRIMARY KEY,\n    {d.par_name} TEXT NOT NULL UNIQUE,\n    {d.par_extra} TEXT NOT NULL\n);",
        ent_cols,
        f"CREATE TABLE IF NOT EXISTS {d.item} (\n    {d.item_id} INTEGER PRIMARY KEY,\n    {d.item_name} TEXT NOT NULL UNIQUE,\n"
        f"    {d.par_id} INTEGER NOT NULL REFERENCES {d.par}({d.par_id}),\n    {d.item_date} TEXT NOT NULL,\n"
        f"    {d.item_num} REAL NOT NULL CHECK ({d.item_num} >= 0)\n);",
        f"CREATE TABLE IF NOT EXISTS {d.link} (\n    {d.ent_id} INTEGER NOT NULL REFERENCES {d.ent}({d.ent_id}),\n"
        f"    {d.item_id} INTEGER NOT NULL REFERENCES {d.item}({d.item_id}),\n    {d.link_role} TEXT NOT NULL,\n"
        f"    {d.link_num} REAL NOT NULL CHECK ({d.link_num} >= 0),\n    PRIMARY KEY ({d.ent_id}, {d.item_id})\n);",
        d.distractor,
    ])


def rand_date(rng: random.Random, start_year: int, end_year: int) -> str:
    start = date(start_year, 1, 1)
    span = (date(end_year, 12, 28) - start).days
    return (start + timedelta(days=rng.randrange(span))).isoformat()


def build_db(d: Domain, path: Path, rng: random.Random) -> sqlite3.Connection:
    if path.exists():
        path.unlink()
    conn = sqlite3.connect(path)
    conn.executescript("PRAGMA foreign_keys = ON;\n" + schema_ddl(d))
    pars = d.par_values
    conn.executemany(f"INSERT INTO {d.par} VALUES (?,?,?)",
                     [(i + 1, en, extra) for i, (en, _ar, extra) in enumerate(pars)])
    # the last parent row is often left empty so 'has no ...' questions return rows
    n_ent = rng.randint(14, 22)
    used_names, ent_rows = set(), []
    base_id = rng.choice([100, 200, 500, 1000, 3000])
    nums = rng.sample(range(*d.ent_num_range), n_ent)
    for k in range(n_ent):
        while True:
            first, last = rng.choice(FIRST), rng.choice(LAST)
            if (first, last) not in used_names:
                used_names.add((first, last))
                break
        names = [first, last] if len(d.ent_names) == 2 else [f"{first} {last}"]
        eid = base_id + k + 1
        email = f"{first.lower()}.{last.lower()}@{d.email_domain if rng.random() < 0.8 else 'example.org'}"
        par = rng.randint(1, len(pars) - 1) if rng.random() < 0.9 else rng.randint(1, len(pars))
        row = [eid, *names, email, par, rng.choice(d.ent_cat_values), rand_date(rng, 2014, 2025), float(nums[k])]
        if d.ent_self:
            row.append(None if k < 3 else base_id + rng.randint(1, min(k, 3)))
        ent_rows.append(tuple(row))
    conn.executemany(f"INSERT INTO {d.ent} VALUES ({','.join('?' * len(ent_rows[0]))})", ent_rows)
    item_nums = rng.sample(range(*d.item_num_range), len(d.item_values))
    item_rows = [(i + 1, en, rng.randint(1, len(pars) - 1), rand_date(rng, 2018, 2026), float(item_nums[i]))
                 for i, (en, _ar) in enumerate(d.item_values)]
    conn.executemany(f"INSERT INTO {d.item} VALUES (?,?,?,?,?)", item_rows)
    link_rows, seen = [], set()
    linked_entities = rng.sample([r[0] for r in ent_rows], k=max(3, n_ent - rng.randint(2, 5)))
    for eid in linked_entities:
        for item in rng.sample([r[0] for r in item_rows], k=rng.randint(1, 3)):
            if (eid, item) not in seen:
                seen.add((eid, item))
                link_rows.append((eid, item, rng.choice(d.link_role_values), float(rng.randint(*d.link_num_range))))
    conn.executemany(f"INSERT INTO {d.link} VALUES (?,?,?,?)", link_rows)
    conn.commit()
    d.rows = {"ent": ent_rows, "item": item_rows, "link": link_rows}
    return conn


# --------------------------------------------------------------------------- templates

Template = Callable[[Domain, random.Random], "tuple[list[str], list[str], str] | None"]


def two_names(d: Domain) -> bool:
    return len(d.ent_names) == 2


def ent_select(d: Domain, alias: str | None = None) -> str:
    p = f"{alias}." if alias else ""
    return ", ".join([f"{p}{d.ent_id}"] + [f"{p}{c}" for c in d.ent_names])


def name_order(d: Domain, alias: str | None = None) -> str:
    p = f"{alias}." if alias else ""
    return f"{p}{d.ent_names[-1]}, {p}{d.ent_names[0]}" if two_names(d) else f"{p}{d.ent_names[0]}"


def pick_par(d: Domain, rng: random.Random, need_members: bool = True):
    used = {r[4 if two_names(d) else 3] for r in d.rows["ent"]}
    options = [i for i in range(len(d.par_values)) if (i + 1) in used or not need_members]
    i = rng.choice(options)
    return d.par_values[i]


def T_count_ent(d, rng):
    E, A = d.en, d.ar
    return ([f"How many {E['ent_pl']} are there?", f"What is the total number of {E['ent_pl']}?", f"Count all {E['ent_pl']}."],
            [f"كم عدد {A['ent_pl']}؟", f"ما إجمالي عدد {A['ent_pl']}؟"],
            f"SELECT COUNT(*) AS {d.ent}_count FROM {d.ent};")


def T_count_par(d, rng):
    E, A = d.en, d.ar
    return ([f"How many {E['par_pl']} are there?", f"Count the {E['par_pl']}."],
            [f"كم عدد {A['par_pl']}؟", f"ما عدد {A['par_pl']} الموجودة؟"],
            f"SELECT COUNT(*) AS {d.par}_count FROM {d.par};")


def T_sorted(d, rng):
    E, A = d.en, d.ar
    key = "last name" if two_names(d) else "name"
    key_ar = "اسم العائلة" if two_names(d) else "الاسم"
    return ([f"List all {E['ent_pl']} alphabetically by {key}.", f"Show every {E['ent_sg']} sorted by {key}."],
            [f"اعرض جميع {A['ent_pl']} مرتبين أبجديًا حسب {key_ar}.", f"رتب {A['ent_pl']} حسب {key_ar}."],
            f"SELECT {ent_select(d)} FROM {d.ent} ORDER BY {name_order(d)};")


def T_join_filter(d, rng):
    E, A = d.en, d.ar
    en_name, ar_name, _ = pick_par(d, rng)
    a = d.a
    name_cols = ", ".join(f"{a['e']}.{c}" for c in d.ent_names)
    return ([f"Show the names and {E['cat']} of {E['ent_pl']} in the {en_name} {E['par_sg']}.",
             f"Which {E['ent_pl']} belong to {en_name}? Include their {E['cat']}."],
            [f"اعرض أسماء {A['ent_pl']} و{A['cat']} في {A['par_sg']} {ar_name}.",
             f"من {A['ent_pl']} التابعون لـ{A['par_def']} {ar_name}؟ مع {A['cat']}."],
            f"SELECT {name_cols}, {a['e']}.{d.ent_cat} FROM {d.ent} {a['e']} "
            f"JOIN {d.par} {a['p']} ON {a['p']}.{d.par_id}={a['e']}.{d.par_id} WHERE {a['p']}.{d.par_name}='{en_name}' "
            f"ORDER BY {name_order(d, a['e'])};")


def _threshold(d, rng):
    vals = sorted(r[-2] if d.ent_self else r[-1] for r in d.rows["ent"])
    return int(vals[rng.randint(len(vals) // 3, 2 * len(vals) // 3)] // 10 * 10)


def T_num_gt(d, rng):
    E, A = d.en, d.ar
    t = _threshold(d, rng)
    return ([f"Which {E['ent_pl']} have a {E['num']} greater than {t}?", f"List {E['ent_pl']} whose {E['num']} is above {t}."],
            [f"من {A['ent_pl']} الذين يزيد {A['num']} لديهم على {t}؟", f"اعرض {A['ent_pl']} الذين {A['num']} أكبر من {t}."],
            f"SELECT {ent_select(d)}, {d.ent_num} FROM {d.ent} WHERE {d.ent_num} > {t} ORDER BY {d.ent_num} DESC;")


def T_num_between(d, rng):
    E, A = d.en, d.ar
    lo, hi = sorted(rng.sample(range(*d.ent_num_range), 2))
    lo, hi = lo // 10 * 10, hi // 10 * 10
    return ([f"List {E['ent_pl']} whose {E['num']} is between {lo} and {hi}."],
            [f"اعرض {A['ent_pl']} الذين يتراوح {A['num']} لديهم بين {lo} و{hi}."],
            f"SELECT {ent_select(d)}, {d.ent_num} FROM {d.ent} WHERE {d.ent_num} BETWEEN {lo} AND {hi} ORDER BY {d.ent_num};")


def T_agg(fn, en_word, ar_word, alias):
    def t(d, rng):
        E, A = d.en, d.ar
        expr = f"ROUND({fn}({d.ent_num}),2)" if fn == "AVG" else f"{fn}({d.ent_num})"
        return ([f"What is the {en_word} {E['num']} of all {E['ent_pl']}?", f"Give me the {en_word} {E['num']}."],
                [f"ما {ar_word} {A['num']} لجميع {A['ent_pl']}؟", f"احسب {ar_word} {A['num']}."],
                f"SELECT {expr} AS {alias}_{d.ent_num} FROM {d.ent};")
    return t


def T_avg_per_par(d, rng):
    E, A = d.en, d.ar
    a = d.a
    return ([f"Show the average {E['num']} for each {E['par_sg']}.", f"What is the average {E['num']} per {E['par_sg']}?"],
            [f"اعرض متوسط {A['num']} في كل {A['par_sg']}.", f"ما متوسط {A['num']} لكل {A['par_sg']}؟"],
            f"SELECT {a['p']}.{d.par_name}, ROUND(AVG({a['e']}.{d.ent_num}),2) AS average_{d.ent_num} FROM {d.par} {a['p']} "
            f"JOIN {d.ent} {a['e']} ON {a['e']}.{d.par_id}={a['p']}.{d.par_id} GROUP BY {a['p']}.{d.par_id},{a['p']}.{d.par_name} "
            f"ORDER BY {a['p']}.{d.par_name};")


def T_count_per_cat(d, rng):
    E, A = d.en, d.ar
    return ([f"How many {E['ent_pl']} are there for each {E['cat']}?", f"Count {E['ent_pl']} by {E['cat']}."],
            [f"كم عدد {A['ent_pl']} في كل {A['cat']}؟", f"احسب عدد {A['ent_pl']} حسب {A['cat']}."],
            f"SELECT {d.ent_cat}, COUNT(*) AS {d.ent}_count FROM {d.ent} GROUP BY {d.ent_cat} ORDER BY {d.ent}_count DESC, {d.ent_cat};")


MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]
MONTHS_AR = ["يناير", "فبراير", "مارس", "أبريل", "مايو", "يونيو", "يوليو", "أغسطس", "سبتمبر", "أكتوبر", "نوفمبر", "ديسمبر"]


def T_date_after(d, rng):
    E, A = d.en, d.ar
    y, m = rng.randint(2017, 2023), rng.randint(1, 12)
    return ([f"Which {E['ent_pl']} {E['date_verb']} after {MONTHS[m-1]} 1, {y}?"],
            [f"من {A['ent_pl']} الذين {A['date_verb']} بعد 1 {MONTHS_AR[m-1]} {y}؟"],
            f"SELECT {ent_select(d)}, {d.ent_date} FROM {d.ent} WHERE {d.ent_date} > '{y}-{m:02d}-01' ORDER BY {d.ent_date};")


def T_date_before(d, rng):
    E, A = d.en, d.ar
    y = rng.randint(2016, 2022)
    return ([f"List {E['ent_pl']} who {E['date_verb']} before {y}."],
            [f"اعرض {A['ent_pl']} الذين {A['date_verb']} قبل عام {y}."],
            f"SELECT {ent_select(d)}, {d.ent_date} FROM {d.ent} WHERE {d.ent_date} < '{y}-01-01' ORDER BY {d.ent_date};")


def T_count_year(d, rng):
    E, A = d.en, d.ar
    y = rng.choice(sorted({r[[*range(len(r))][-3 if d.ent_self else -2]][:4] for r in d.rows["ent"]}))
    return ([f"How many {E['ent_pl']} {E['date_verb']} in {y}?"],
            [f"كم عدد {A['ent_pl']} الذين {A['date_verb']} في عام {y}؟"],
            f"SELECT COUNT(*) AS {d.ent}_in_{y} FROM {d.ent} WHERE strftime('%Y',{d.ent_date})='{y}';")


def T_count_by_year(d, rng):
    E, A = d.en, d.ar
    return ([f"Count {E['ent_pl']} by the year they {E['date_verb']}.", f"How many {E['ent_pl']} {E['date_verb']} each year?"],
            [f"احسب عدد {A['ent_pl']} حسب سنة {A['date']}.", f"كم عدد {A['ent_pl']} في كل سنة حسب {A['date']}؟"],
            f"SELECT strftime('%Y',{d.ent_date}) AS year, COUNT(*) AS {d.ent}_count FROM {d.ent} GROUP BY year ORDER BY year;")


def T_null_self(d, rng):
    if not d.ent_self:
        return None
    E, A = d.en, d.ar
    return ([f"Which {E['ent_pl']} do not have a {E['self']}?"],
            [f"من {A['ent_pl']} الذين ليس لديهم {A['self']}؟"],
            f"SELECT {ent_select(d)}, {d.ent_cat} FROM {d.ent} WHERE {d.ent_self} IS NULL ORDER BY {d.ent_id};")


def T_self_join(d, rng):
    if not d.ent_self:
        return None
    E, A = d.en, d.ar
    a = d.a["e"]
    m = "s" + a
    sel = ", ".join(f"{m}.{c} AS {E['self'].replace(' ', '_')}_{c}" for c in d.ent_names)
    return ([f"Show each {E['ent_sg']} with their {E['self']}'s name."],
            [f"اعرض كل {A['ent_sg']} مع اسم {A['self']}."],
            f"SELECT {ent_select(d, a)}, {sel} FROM {d.ent} {a} JOIN {d.ent} {m} ON {m}.{d.ent_id}={a}.{d.ent_self} ORDER BY {a}.{d.ent_id};")


def T_left_self(d, rng):
    if not d.ent_self:
        return None
    E, A = d.en, d.ar
    a = d.a["e"]
    m = "s" + a
    sel = ", ".join(f"{m}.{c} AS {E['self'].replace(' ', '_')}_{c}" for c in d.ent_names)
    return ([f"List all {E['ent_pl']} and their {E['self']}, including those without one."],
            [f"اعرض جميع {A['ent_pl']} مع {A['self']}، بمن فيهم من ليس لديهم {A['self']}."],
            f"SELECT {ent_select(d, a)}, {sel} FROM {d.ent} {a} LEFT JOIN {d.ent} {m} ON {m}.{d.ent_id}={a}.{d.ent_self} ORDER BY {a}.{d.ent_id};")


def T_self_group(d, rng):
    if not d.ent_self:
        return None
    E, A = d.en, d.ar
    a = d.a["e"]
    m = "s" + a
    return ([f"How many {E['ent_pl']} does each {E['self']} have?"],
            [f"كم عدد {A['ent_pl']} التابعين لكل {A['self']}؟"],
            f"SELECT {ent_select(d, m)}, COUNT({a}.{d.ent_id}) AS {d.ent}_count FROM {d.ent} {m} JOIN {d.ent} {a} ON {a}.{d.ent_self}={m}.{d.ent_id} "
            f"GROUP BY {ent_select(d, m)} ORDER BY {d.ent}_count DESC, {m}.{d.ent_id};")


def T_self_filter(d, rng):
    if not d.ent_self:
        return None
    E, A = d.en, d.ar
    bosses = sorted({r[-1] for r in d.rows["ent"] if r[-1] is not None})
    boss = rng.choice(bosses)
    a = d.a["e"]
    return ([f"Which {E['ent_pl']} have {E['ent_sg']} {boss} as their {E['self']}?"],
            [f"من {A['ent_pl']} الذين {A['self']} لهم هو {A['ent_def']} رقم {boss}؟"],
            f"SELECT {ent_select(d)} FROM {d.ent} WHERE {d.ent_self}={boss} ORDER BY {d.ent_id};")


def T_not_exists(d, rng):
    E, A = d.en, d.ar
    a, l = d.a["e"], d.a["l"]
    return ([f"Which {E['ent_pl']} are not linked to any {E['item_sg']}?", f"List {E['ent_pl']} with no {E['item_sg']}."],
            [f"من {A['ent_pl']} غير المرتبطين بأي {A['item_sg']}؟"],
            f"SELECT {ent_select(d, a)} FROM {d.ent} {a} WHERE NOT EXISTS (SELECT 1 FROM {d.link} {l} WHERE {l}.{d.ent_id}={a}.{d.ent_id}) ORDER BY {a}.{d.ent_id};")


def T_distinct_link(d, rng):
    E, A = d.en, d.ar
    return ([f"How many distinct {E['ent_pl']} are linked to a {E['item_sg']}?"],
            [f"كم عدد {A['ent_pl']} المختلفين المرتبطين بـ{A['item_sg']}؟"],
            f"SELECT COUNT(DISTINCT {d.ent_id}) AS linked_{d.ent}_count FROM {d.link};")


def T_multi_join(d, rng):
    E, A = d.en, d.ar
    used = {r[1] for r in d.rows["link"]}
    idx = rng.choice([i for i, row in enumerate(d.item_values) if (i + 1) in used])
    en_item, ar_item = d.item_values[idx]
    a, l, i = d.a["e"], d.a["l"], d.a["i"]
    return ([f"List the {E['ent_pl']} {E['link_verb']} {en_item} with their {E['role']}."],
            [f"اعرض {A['ent_pl']} {A['link_verb']} {A['item_def']} {ar_item} مع {A['role']}."],
            f"SELECT {ent_select(d, a)}, {l}.{d.link_role} FROM {d.ent} {a} JOIN {d.link} {l} ON {l}.{d.ent_id}={a}.{d.ent_id} "
            f"JOIN {d.item} {i} ON {i}.{d.item_id}={l}.{d.item_id} WHERE {i}.{d.item_name}='{en_item}' ORDER BY {a}.{d.ent_id};")


def T_item_gt(d, rng):
    E, A = d.en, d.ar
    vals = sorted(r[4] for r in d.rows["item"])
    t = int(vals[rng.randint(1, len(vals) - 2)] // 10 * 10)
    return ([f"Which {E['item_pl']} have a {E['item_num']} greater than {t}?"],
            [f"ما {A['item_pl']} التي تتجاوز {A['item_num']} فيها {t}؟"],
            f"SELECT {d.item_name}, {d.item_num} FROM {d.item} WHERE {d.item_num} > {t} ORDER BY {d.item_num} DESC;")


def T_item_sum_per_par(d, rng):
    E, A = d.en, d.ar
    p, i = d.a["p"], d.a["i"]
    return ([f"Show the total {E['item_num']} of {E['item_pl']} for each {E['par_sg']}."],
            [f"اعرض إجمالي {A['item_num']} لـ{A['item_pl']} في كل {A['par_sg']}."],
            f"SELECT {p}.{d.par_name}, COALESCE(SUM({i}.{d.item_num}),0) AS total_{d.item_num} FROM {d.par} {p} LEFT JOIN {d.item} {i} "
            f"ON {i}.{d.par_id}={p}.{d.par_id} GROUP BY {p}.{d.par_id},{p}.{d.par_name} ORDER BY {p}.{d.par_name};")


def T_item_count_per_par(d, rng):
    E, A = d.en, d.ar
    p, i = d.a["p"], d.a["i"]
    return ([f"How many {E['item_pl']} belong to each {E['par_sg']}?"],
            [f"كم عدد {A['item_pl']} التابعة لكل {A['par_sg']}؟"],
            f"SELECT {p}.{d.par_name}, COUNT({i}.{d.item_id}) AS {d.item}_count FROM {d.par} {p} LEFT JOIN {d.item} {i} "
            f"ON {i}.{d.par_id}={p}.{d.par_id} GROUP BY {p}.{d.par_id},{p}.{d.par_name} ORDER BY {d.item}_count DESC,{p}.{d.par_name};")


def T_par_no_item(d, rng):
    E, A = d.en, d.ar
    p, i = d.a["p"], d.a["i"]
    return ([f"Which {E['par_pl']} have no {E['item_pl']}?"],
            [f"ما {A['par_pl']} التي لا تملك {A['item_pl']}؟"],
            f"SELECT {p}.{d.par_id}, {p}.{d.par_name} FROM {d.par} {p} LEFT JOIN {d.item} {i} ON {i}.{d.par_id}={p}.{d.par_id} "
            f"WHERE {i}.{d.item_id} IS NULL ORDER BY {p}.{d.par_name};")


def T_having_sum(d, rng):
    E, A = d.en, d.ar
    sums = {}
    for r in d.rows["link"]:
        sums[r[1]] = sums.get(r[1], 0) + r[3]
    t = int(sorted(sums.values())[len(sums) // 2] // 5 * 5)
    i, l = d.a["i"], d.a["l"]
    return ([f"Which {E['item_pl']} have at least {t} {E['link_num']} in total?"],
            [f"ما {A['item_pl']} التي يبلغ مجموع {A['link_num']} لها {t} على الأقل؟"],
            f"SELECT {i}.{d.item_name}, SUM({l}.{d.link_num}) AS total_{d.link_num} FROM {d.item} {i} JOIN {d.link} {l} ON {l}.{d.item_id}={i}.{d.item_id} "
            f"GROUP BY {i}.{d.item_id},{i}.{d.item_name} HAVING SUM({l}.{d.link_num})>={t} ORDER BY total_{d.link_num} DESC;")


def T_link_per_ent(d, rng):
    E, A = d.en, d.ar
    a, l = d.a["e"], d.a["l"]
    return ([f"How many {E['link_num']} does each {E['ent_sg']} have in total?"],
            [f"كم مجموع {A['link_num']} لكل {A['ent_sg']}؟"],
            f"SELECT {ent_select(d, a)}, COALESCE(SUM({l}.{d.link_num}),0) AS total_{d.link_num} FROM {d.ent} {a} LEFT JOIN {d.link} {l} "
            f"ON {l}.{d.ent_id}={a}.{d.ent_id} GROUP BY {ent_select(d, a)} ORDER BY total_{d.link_num} DESC, {a}.{d.ent_id};")


def T_avg_link(d, rng):
    E, A = d.en, d.ar
    return ([f"What is the average {E['link_num']} per assignment?"],
            [f"ما متوسط {A['link_num']} لكل تكليف؟"],
            f"SELECT ROUND(AVG({d.link_num}),2) AS average_{d.link_num} FROM {d.link};")


def T_ent_items(d, rng):
    E, A = d.en, d.ar
    eid = rng.choice([r[0] for r in d.rows["link"]])
    i, l = d.a["i"], d.a["l"]
    return ([f"List the {E['item_pl']} and {E['role']} for {E['ent_sg']} {eid}."],
            [f"اعرض {A['item_pl']} و{A['role']} لـ{A['ent_def']} رقم {eid}."],
            f"SELECT {i}.{d.item_name}, {l}.{d.link_role}, {l}.{d.link_num} FROM {d.link} {l} JOIN {d.item} {i} ON {i}.{d.item_id}={l}.{d.item_id} "
            f"WHERE {l}.{d.ent_id}={eid} ORDER BY {i}.{d.item_name};")


def T_concat(d, rng):
    if not two_names(d):
        return None
    E, A = d.en, d.ar
    f, l = d.ent_names
    return ([f"Show each {E['ent_sg']}'s full name in one column."],
            [f"اعرض الاسم الكامل لكل {A['ent_sg']} في عمود واحد."],
            f"SELECT {d.ent_id}, {f}||' '||{l} AS full_name FROM {d.ent} ORDER BY {l}, {f};")


def T_email(d, rng):
    E, A = d.en, d.ar
    dom = rng.choice([d.email_domain, "example.org"])
    return ([f"Which {E['ent_pl']} have an email address ending in {dom}?"],
            [f"من {A['ent_pl']} الذين ينتهي بريدهم الإلكتروني بـ {dom}؟"],
            f"SELECT {ent_select(d)}, {d.ent_email} FROM {d.ent} WHERE {d.ent_email} LIKE '%@{dom}' ORDER BY {d.ent_id};")


def T_starts(d, rng):
    E, A = d.en, d.ar
    letter = rng.choice(sorted({r[1][0] for r in d.rows["ent"]}))
    col = d.ent_names[0]
    word = "first name" if two_names(d) else "name"
    return ([f"Which {E['ent_pl']} have a {word} starting with {letter}?"],
            [f"من {A['ent_pl']} الذين يبدأ اسمهم بحرف {letter}؟"],
            f"SELECT {ent_select(d)} FROM {d.ent} WHERE {col} LIKE '{letter}%' ORDER BY {col};")


def T_cat_contains(d, rng):
    E, A = d.en, d.ar
    val = rng.choice(d.ent_cat_values)
    frag = val.split()[0][:5]
    return ([f"List {E['ent_pl']} whose {E['cat']} contains '{frag}'."],
            [f"اعرض {A['ent_pl']} الذين يتضمن {A['cat']} لديهم '{frag}'."],
            f"SELECT {ent_select(d)}, {d.ent_cat} FROM {d.ent} WHERE {d.ent_cat} LIKE '%{frag}%' ORDER BY {d.ent_cat}, {d.ent_names[0]};")


def T_correlated(d, rng):
    E, A = d.en, d.ar
    a = d.a["e"]
    b = a + "2"
    return ([f"Which {E['ent_pl']} have a {E['num']} above the average of their {E['par_sg']}?"],
            [f"من {A['ent_pl']} الذين {A['num']} لديهم أعلى من متوسط {A['par_def']} التابعين له؟"],
            f"SELECT {ent_select(d, a)}, {a}.{d.ent_num} FROM {d.ent} {a} WHERE {a}.{d.ent_num}>(SELECT AVG({b}.{d.ent_num}) FROM {d.ent} {b} "
            f"WHERE {b}.{d.par_id}={a}.{d.par_id}) ORDER BY {a}.{d.ent_num} DESC;")


def T_top(n, desc):
    def t(d, rng):
        E, A = d.en, d.ar
        if n == 1 and desc:
            en = [f"Which {E['ent_sg']} has the highest {E['num']}?"]
            ar = [f"من {A['ent_def']} صاحب أعلى {A['num']}؟"]
        elif n == 1:
            en = [f"Which {E['ent_sg']} has the lowest {E['num']}?"]
            ar = [f"من {A['ent_def']} صاحب أقل {A['num']}؟"]
        else:
            en = [f"Show the top {n} {E['ent_pl']} by {E['num']}."]
            ar = [f"اعرض أعلى {n} {A['ent_pl']} من حيث {A['num']}."]
        return (en, ar, f"SELECT {ent_select(d)}, {d.ent_num} FROM {d.ent} ORDER BY {d.ent_num} {'DESC' if desc else 'ASC'} LIMIT {n};")
    return t


def T_join_sort(d, rng):
    E, A = d.en, d.ar
    en_name, ar_name, _ = pick_par(d, rng)
    a, p = d.a["e"], d.a["p"]
    return ([f"List {en_name} {E['ent_pl']} from earliest to latest {E['date']}."],
            [f"اعرض {A['ent_pl']} في {A['par_def']} {ar_name} من الأقدم إلى الأحدث حسب {A['date']}."],
            f"SELECT {ent_select(d, a)}, {a}.{d.ent_date} FROM {d.ent} {a} JOIN {d.par} {p} ON {p}.{d.par_id}={a}.{d.par_id} "
            f"WHERE {p}.{d.par_name}='{en_name}' ORDER BY {a}.{d.ent_date};")


def T_par_having(d, rng):
    E, A = d.en, d.ar
    n = rng.randint(2, 4)
    a, p = d.a["e"], d.a["p"]
    return ([f"Which {E['par_pl']} have more than {n} {E['ent_pl']}?"],
            [f"ما {A['par_pl']} التي تضم أكثر من {n} من {A['ent_pl']}؟"],
            f"SELECT {p}.{d.par_name}, COUNT({a}.{d.ent_id}) AS {d.ent}_count FROM {d.par} {p} JOIN {d.ent} {a} ON {a}.{d.par_id}={p}.{d.par_id} "
            f"GROUP BY {p}.{d.par_id},{p}.{d.par_name} HAVING COUNT({a}.{d.ent_id})>{n} ORDER BY {d.ent}_count DESC;")


def T_item_top(d, rng):
    E, A = d.en, d.ar
    return ([f"Which {E['item_sg']} has the largest {E['item_num']}?"],
            [f"ما {A['item_def']} صاحب أكبر {A['item_num']}؟"],
            f"SELECT {d.item_id}, {d.item_name}, {d.item_num} FROM {d.item} ORDER BY {d.item_num} DESC LIMIT 1;")


def T_par_top_avg(d, rng):
    E, A = d.en, d.ar
    a, p = d.a["e"], d.a["p"]
    return ([f"Which {E['par_sg']} has the highest average {E['num']}?"],
            [f"ما {A['par_def']} صاحب أعلى متوسط {A['num']}؟"],
            f"SELECT {p}.{d.par_name}, ROUND(AVG({a}.{d.ent_num}),2) AS average_{d.ent_num} FROM {d.par} {p} JOIN {d.ent} {a} "
            f"ON {a}.{d.par_id}={p}.{d.par_id} GROUP BY {p}.{d.par_id},{p}.{d.par_name} ORDER BY average_{d.ent_num} DESC LIMIT 1;")


def T_count_in_extra(d, rng):
    E, A = d.en, d.ar
    extra = rng.choice(sorted({v[2] for v in d.par_values}))
    a, p = d.a["e"], d.a["p"]
    return ([f"How many {E['ent_pl']} work in {E['par_pl']} whose {E['extra']} is {extra}?"],
            [f"كم عدد {A['ent_pl']} في {A['par_pl']} التي {A['extra']} فيها {extra}؟"],
            f"SELECT COUNT(*) AS {d.ent}_count FROM {d.ent} {a} JOIN {d.par} {p} ON {p}.{d.par_id}={a}.{d.par_id} WHERE {p}.{d.par_extra}='{extra}';")


def T_not_in_item(d, rng):
    E, A = d.en, d.ar
    used = {r[1] for r in d.rows["link"]}
    idx = rng.choice([i for i, row in enumerate(d.item_values) if (i + 1) in used])
    en_item, ar_item = d.item_values[idx]
    a, l, i = d.a["e"], d.a["l"], d.a["i"]
    return ([f"Which {E['ent_pl']} are not {E['link_verb']} {en_item}?"],
            [f"من {A['ent_pl']} غير {A['link_verb']} {A['item_def']} {ar_item}؟"],
            f"SELECT {ent_select(d, a)} FROM {d.ent} {a} WHERE {a}.{d.ent_id} NOT IN (SELECT {l}.{d.ent_id} FROM {d.link} {l} "
            f"JOIN {d.item} {i} ON {i}.{d.item_id}={l}.{d.item_id} WHERE {i}.{d.item_name}='{en_item}') ORDER BY {a}.{d.ent_id};")


def T_items_after(d, rng):
    E, A = d.en, d.ar
    y = rng.randint(2019, 2024)
    return ([f"Which {E['item_pl']} have a {E['item_date']} in {y} or later?"],
            [f"ما {A['item_pl']} التي {A['item_date']} لها في عام {y} أو بعده؟"],
            f"SELECT {d.item_name}, {d.item_date} FROM {d.item} WHERE {d.item_date} >= '{y}-01-01' ORDER BY {d.item_date};")


TEMPLATES: dict[str, Template] = {
    "count": T_count_ent, "count_parent": T_count_par, "sorting": T_sorted, "join_filter": T_join_filter,
    "filter_sort": T_num_gt, "range_filter": T_num_between,
    "avg": T_agg("AVG", "average", "متوسط", "average"), "min": T_agg("MIN", "lowest", "أقل", "minimum"),
    "max": T_agg("MAX", "highest", "أعلى", "maximum"), "sum": T_agg("SUM", "total", "إجمالي", "total"),
    "group_by_join": T_avg_per_par, "group_by": T_count_per_cat, "date_filter_after": T_date_after,
    "date_filter_before": T_date_before, "date_aggregation": T_count_year, "date_group_by": T_count_by_year,
    "null_check": T_null_self, "self_join": T_self_join, "left_self_join": T_left_self, "self_join_group": T_self_group,
    "self_join_filter": T_self_filter, "not_exists": T_not_exists, "distinct_count": T_distinct_link,
    "multi_join": T_multi_join, "item_filter": T_item_gt, "aggregate_join": T_item_sum_per_par,
    "count_join": T_item_count_per_par, "left_join_null": T_par_no_item, "having": T_having_sum,
    "link_per_entity": T_link_per_ent, "avg_link": T_avg_link, "entity_items": T_ent_items, "string_concat": T_concat,
    "email_filter": T_email, "prefix_filter": T_starts, "contains_filter": T_cat_contains,
    "correlated_subquery": T_correlated, "top_1": T_top(1, True), "bottom_1": T_top(1, False), "top_3": T_top(3, True),
    "join_sort": T_join_sort, "parent_having": T_par_having, "item_top": T_item_top, "top_aggregate": T_par_top_avg,
    "count_by_parent_attr": T_count_in_extra, "not_in_join": T_not_in_item, "item_date_filter": T_items_after,
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data/synthetic")
    parser.add_argument("--seed", type=int, default=20261208)
    parser.add_argument("--train-variants", type=int, default=10, help="random instantiations per template in train domains")
    parser.add_argument("--val-variants", type=int, default=2)
    args = parser.parse_args()
    out = Path(args.out)
    (out / "dbs").mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    splits: dict[str, list[dict]] = {"train": [], "validation": []}
    stats = {}
    for d in make_domains():
        db_path = out / "dbs" / f"{d.name}.sqlite"
        conn = build_db(d, db_path, rng)
        schema = schema_ddl(d)
        seen = set()
        variants = args.train_variants if d.split == "train" else args.val_variants
        count = 0
        for tname, template in TEMPLATES.items():
            for _ in range(variants):
                spec = template(d, rng)
                if spec is None:
                    break
                en_qs, ar_qs, sql = spec
                try:
                    cur = conn.execute(sql)
                    cols = [c[0] for c in cur.description]
                    result = [dict(zip(cols, row)) for row in cur.fetchall()]
                except sqlite3.Error as exc:
                    raise RuntimeError(f"{d.name}/{tname}: {exc}\n{sql}") from exc
                for lang, qs in (("en", en_qs), ("ar", ar_qs)):
                    q = rng.choice(qs)
                    key = (q, sql)
                    if key in seen:
                        continue
                    seen.add(key)
                    # half the prompts start with a PRAGMA line, like many real schema files
                    context = ("PRAGMA foreign_keys = ON;\n" + schema) if rng.random() < 0.5 else schema
                    splits[d.split].append({
                        "example_id": f"SYN-{d.name}-{tname}-{len(seen):03d}-{lang}",
                        "language": lang, "question": q, "context": context, "answer": sql,
                        "category": tname, "domain": d.name, "database": f"dbs/{d.name}.sqlite",
                        "expected_columns": cols, "expected_result": result, "source": "synthetic_v1",
                    })
                    count += 1
        conn.close()
        stats[d.name] = {"split": d.split, "examples": count}
    for split, rows in splits.items():
        rng.shuffle(rows)
        with (out / f"synthetic_{split}.jsonl").open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    manifest = {
        "generator": "build_synthetic_dataset.py", "seed": args.seed, "templates": len(TEMPLATES),
        "domains": stats, "train_examples": len(splits["train"]), "validation_examples": len(splits["validation"]),
        "hr_schema_used": False, "golden_used": False,
        "validation_policy": "validation domains (logistics, film) are absent from training",
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

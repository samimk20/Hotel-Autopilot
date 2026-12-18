import sys
import unittest
from unittest.mock import patch
sys.path.insert(0, "/mnt/data")
import hotel_manager_final as hm
ORIGINAL_API = hm.api


class HotelManagerFinalTests(unittest.TestCase):
    def setUp(self):
        hm.reset()
        hm.now[0] = 13 * 60 + 50
        hm.api = lambda *args, **kwargs: (200, {})

    def add_room(self, number, occupied=None, clean=True, cleaner=False):
        n = str(number)
        hm.rooms[n] = {
            "room": int(n), "floor": int(n[0]),
            "rank": 3 if n.endswith("5") else (2 if n.endswith(("3", "4")) else 1),
            "occ": occupied, "clean": clean, "cleaner_inside": cleaner,
        }

    def test_notice_names_only_rooms_and_exact_deadline(self):
        rule = hm.parse_notice_rules(
            "A safety inspector is coming. Rooms 105 and 204 must be empty and clean at 16:50 "
            "and stay that way for one hour. Guests in those rooms need to be moved."
        )
        self.assertEqual(rule["rooms"], {"105", "204"})
        self.assertEqual(rule["floors"], set())
        self.assertEqual(rule["deadline"], 16 * 60 + 50)
        self.assertEqual(rule["until"], 17 * 60 + 50)
        self.assertTrue(rule["clean"])

    def test_notice_does_not_move_guest_three_hours_early(self):
        hm.now[0] = 13 * 60 + 50
        self.add_room(105, occupied="B1")
        self.add_room(205, clean=True)
        hm.bookings["B1"] = {"booking_id": "B1", "guest": "Guest One", "room_type": "family", "status": "checked_in", "arrival_time": "09:00"}
        hm.arrived.add("B1")
        hm.arrived_at["B1"] = 9 * 60
        rule = hm.parse_notice_rules("Room 105 must be empty at 16:50 and stay empty for one hour.")
        hm.add_ban(rule["floors"], rule["rooms"], rule["until"], "test", deadline=rule["deadline"])
        sent = []
        hm.api = lambda method, path, body=None: (sent.append((method, path, body)) or (200, {}))
        hm.h_assign()
        self.assertEqual(sent, [])
        self.assertEqual(hm.housed_room("B1"), "105")

    def test_notice_move_starts_with_35_minutes_left(self):
        hm.now[0] = 16 * 60 + 15
        self.add_room(105, occupied="B1")
        self.add_room(205, clean=True)
        hm.bookings["B1"] = {"booking_id": "B1", "guest": "Guest One", "room_type": "family", "status": "checked_in", "arrival_time": "09:00"}
        hm.arrived.add("B1")
        hm.arrived_at["B1"] = 9 * 60
        rule = hm.parse_notice_rules("Room 105 must be empty and clean at 16:50 and stay that way for one hour.")
        hm.add_ban(rule["floors"], rule["rooms"], rule["until"], "test", deadline=rule["deadline"])
        old_h_rooms = hm.h_rooms
        hm.h_rooms = lambda force=False: True
        sent = []
        hm.api = lambda method, path, body=None: (sent.append((method, path, body)) or (200, {}))
        try:
            hm.h_assign()
        finally:
            hm.h_rooms = old_h_rooms
        self.assertTrue(any(x[1] == "/assign" for x in sent))
        self.assertNotEqual(hm.housed_room("B1"), "105")

    def test_notice_alternate_restriction_words_are_recognised(self):
        a = hm.parse_notice_rules("Do not use room 305 until 18:00.")
        self.assertEqual(a["rooms"], {"305"})
        self.assertTrue(a["sure"])
        b = hm.parse_notice_rules("Rooms 101 and 102 are unavailable until 17:00.")
        self.assertEqual(b["rooms"], {"101", "102"})
        self.assertTrue(b["sure"])

    def test_notice_rooms_are_cleaned_before_other_rooms(self):
        hm.now[0] = 16 * 60 + 18
        for n in ("105", "204", "101", "201", "203"):
            self.add_room(n, clean=False)
            hm.dirty_since[n] = hm.now[0] - 20
        rule = hm.parse_notice_rules("Rooms 105 and 204 must be empty and clean at 16:50 and stay that way for one hour.")
        b = hm.add_ban(rule["floors"], rule["rooms"], rule["until"], "test", deadline=rule["deadline"])
        b["clean_by"] = rule["deadline"]
        sent = []
        hm.api = lambda method, path, body=None: (sent.append(body["room"]) or (200, {}))
        hm.h_clean()
        self.assertEqual(sent, [105, 204])

    def test_future_arrival_room_is_not_stolen_by_existing_guest_move(self):
        hm.now[0] = 16 * 60 + 20
        self.add_room(201, occupied="B1")
        self.add_room(402, clean=True)
        self.add_room(403, clean=True)
        hm.bookings["B1"] = {"booking_id": "B1", "guest": "Guest One", "room_type": "single", "status": "checked_in", "arrival_time": "09:00"}
        hm.bookings["B2"] = {"booking_id": "B2", "guest": "Guest Two", "room_type": "double", "status": "booked", "arrival_time": "20:00"}
        hm.arrived.add("B1")
        hm.arrived_at["B1"] = 9 * 60
        hm.plan["B2"] = "403"
        hm.add_ban([], ["201"], 18 * 60, "test", deadline=16 * 60 + 20)
        old_h_rooms = hm.h_rooms
        hm.h_rooms = lambda force=False: True
        sent = []
        hm.api = lambda method, path, body=None: (sent.append(body.copy()) or (200, {}))
        try:
            hm.h_assign()
        finally:
            hm.h_rooms = old_h_rooms
        assign = next(x for x in sent if "booking_id" in x)
        self.assertEqual(assign["room"], 402)
        self.assertEqual(hm.plan["B2"], "403")

    def test_guest_name_in_room_board_maps_to_booking(self):
        hm.bookings["B1"] = {"booking_id": "B1", "guest": "Alex Morgan", "room_type": "double"}
        self.add_room(203, occupied="Alex Morgan")
        self.assertEqual(hm.housed_room("B1"), "203")

    def test_step_free_comment_requires_floor_one(self):
        nd = hm.needs({"booking_id": "B1", "room_type": "single", "step_free": False,
                       "comment": "My father uses a wheelchair."})
        self.assertTrue(nd["ground_c"])
        self.add_room(101, clean=True)
        self.add_room(201, clean=True)
        options = hm.candidates("B1", nd, set(), 0, True)
        self.assertTrue(options)
        self.assertTrue(all(hm.rooms[n]["floor"] == 1 for _, n in options))

    def test_hazard_message_escalates_and_restricts_room(self):
        self.add_room(302, occupied="B1")
        hm.bookings["B1"] = {"booking_id": "B1", "guest": "Guest One", "room_type": "double", "status": "checked_in"}
        hm.arrived.add("B1")
        hm.process_event({"event_id": 1, "type": "message.received", "occurred_at": "18:01", "data": {
            "message_id": "M1", "booking_id": "B1", "text": "There is a burning smell coming from the power socket by my bed."
        }})
        sent = []
        hm.api = lambda method, path, body=None: (sent.append((method, path, body.copy() if body else None)) or (200, {}))
        hm.h_messages()
        reply = next(x[2] for x in sent if x[1] == "/reply")
        self.assertTrue(reply["escalate"])
        self.assertIn("safety", reply["topics"])
        self.assertIn("room_problem", reply["topics"])
        self.assertTrue(any(b["src"] == "hazard:302" for b in hm.bans))
        self.assertTrue(hm.repair_q)

    def test_refund_escalates_without_promising_money(self):
        topics, repair = hm.classify_rules("I want my money back for last night.")
        self.assertIn("refund", topics)
        self.assertFalse(repair)
        self.assertTrue("can't promise" in hm.reply_text(topics, False).lower())

    def test_repair_slot_releases_after_45_minutes_plus_buffer_if_event_missing(self):
        hm.now[0] = 11 * 60
        self.add_room(101)
        self.add_room(102)
        hm.repair_busy[:] = ["101", 10 * 60]
        hm.queue_repair("102", 1)
        sent = []
        hm.api = lambda method, path, body=None: (sent.append((method, path, body)) or (200, {}))
        hm.h_repair()
        self.assertEqual(hm.repair_busy[0], "102")
        self.assertEqual(len(sent), 1)

    def test_repair_person_is_not_double_booked(self):
        hm.now[0] = 10 * 60
        self.add_room(101)
        self.add_room(102)
        hm.queue_repair("101", 1)
        hm.queue_repair("102", 1)
        sent = []
        hm.api = lambda method, path, body=None: (sent.append(body["room"]) or (200, {}))
        hm.h_repair()
        hm.h_repair()
        self.assertEqual(len(sent), 1)
        self.assertEqual(hm.repair_busy[0], "101")

    def test_dirty_or_cleaner_occupied_rooms_are_never_assigned(self):
        hm.now[0] = 11 * 60
        hm.bookings["B1"] = {"booking_id": "B1", "room_type": "single", "status": "booked"}
        self.add_room(101, clean=False)
        self.add_room(102, clean=True, cleaner=True)
        old_h_rooms = hm.h_rooms
        hm.h_rooms = lambda force=False: True
        sent = []
        hm.api = lambda method, path, body=None: (sent.append(body) or (200, {}))
        try:
            self.assertFalse(hm.do_assign("B1", hm.bookings["B1"], "101", nd=hm.needs(hm.bookings["B1"])))
            self.assertFalse(hm.do_assign("B1", hm.bookings["B1"], "102", nd=hm.needs(hm.bookings["B1"])))
        finally:
            hm.h_rooms = old_h_rooms
        self.assertEqual(sent, [])

    def test_post_timeout_is_not_retried(self):
        class TimeoutSession:
            def __init__(self):
                self.calls = 0
            def request(self, *args, **kwargs):
                self.calls += 1
                import requests
                raise requests.Timeout("simulated timeout")
        old_session, old_last, old_api = hm.S, hm._last[0], hm.api
        session = TimeoutSession()
        hm.S = session
        hm._last[0] = 0
        hm.api = ORIGINAL_API
        try:
            hm.api("POST", "/assign", {"booking_id": "B1", "room": 101})
        finally:
            hm.S, hm._last[0], hm.api = old_session, old_last, old_api
        self.assertEqual(session.calls, 1)


    def test_housed_guest_is_not_moved_to_another_room_that_still_breaks_floor_limit(self):
        hm.now[0] = 16 * 60
        self.add_room(401, occupied="B1")
        hm.bookings["B1"] = {"booking_id": "B1", "guest": "Guest One", "room_type": "single",
                             "status": "checked_in", "arrival_time": "09:00",
                             "comment": "I am scared of heights; nothing above the second floor."}
        hm.arrived.add("B1")
        hm.arrived_at["B1"] = 9 * 60
        old_h_rooms = hm.h_rooms
        hm.h_rooms = lambda force=False: True
        sent = []
        hm.api = lambda method, path, body=None: (sent.append((method, path, body)) or (200, {}))
        try:
            hm.h_assign()
        finally:
            hm.h_rooms = old_h_rooms
        self.assertEqual(sent, [])
        self.assertEqual(hm.housed_room("B1"), "401")

    def test_severe_safety_message_causes_relocation_when_safe_room_exists(self):
        self.add_room(302, occupied="B1")
        self.add_room(304, clean=True)
        hm.bookings["B1"] = {"booking_id": "B1", "guest": "Guest One", "room_type": "double", "status": "checked_in"}
        hm.arrived.add("B1")
        hm.arrived_at["B1"] = hm.now[0]
        hm.process_event({"event_id": 2, "type": "message.received", "occurred_at": "13:50", "data": {
            "message_id": "M2", "booking_id": "B1", "text": "There is a burning smell near the electrical socket."
        }})
        hm.api = lambda *args, **kwargs: (200, {})
        hm.h_messages()
        old_h_rooms = hm.h_rooms
        hm.h_rooms = lambda force=False: True
        sent = []
        hm.api = lambda method, path, body=None: (sent.append((method, path, body)) or (200, {}))
        try:
            hm.h_assign()
        finally:
            hm.h_rooms = old_h_rooms
        self.assertTrue(any(path == "/assign" for _, path, _ in sent))
        self.assertNotEqual(hm.housed_room("B1"), "302")

    def test_ordinal_floor_comment_is_understood(self):
        nd = hm.needs({"booking_id": "B1", "room_type": "single", "comment": "Please do not put me above the second floor."})
        self.assertEqual(nd["hi"], 2)
        self.add_room(301, clean=True)
        self.add_room(202, clean=True)
        options = hm.candidates("B1", nd, set(), 0, True)
        self.assertTrue(options)
        self.assertTrue(all(hm.rooms[n]["floor"] <= 2 for _, n in options))

    def test_guest_message_rules_do_not_wait_for_external_ai(self):
        calls = []
        old_llm = hm.llm_get
        hm.llm_get = lambda *args, **kwargs: calls.append(args)
        try:
            hm.add_message("M99", "B1", "No hot water. What time is breakfast?", hm.now[0])
        finally:
            hm.llm_get = old_llm
        self.assertEqual(calls, [])
        self.assertIn("room_problem", hm.msgs["M99"]["rules"][0])

    def test_burning_electrical_smell_is_safety_escalation_and_repair(self):
        topics, repair = hm.classify_rules("There is a burning smell from the electrical socket by my bed.")
        self.assertIn("safety", topics)
        self.assertIn("room_problem", topics)
        self.assertTrue(repair)

    def test_string_event_ids_advance_event_cursor(self):
        self.assertEqual(hm.next_cursor({}, [{"event_id": "103"}, {"event_id": "104"}]), "104")

    def test_timing_conversion_for_practice_and_final_is_consistent(self):
        practice_hotel_minutes_per_real_minute = 960 / 12
        final_hotel_minutes_per_real_minute = 960 / 30
        self.assertEqual(practice_hotel_minutes_per_real_minute, 80)
        self.assertEqual(final_hotel_minutes_per_real_minute, 32)
        self.assertAlmostEqual(30 / 80 * 60, 22.5)
        self.assertAlmostEqual(30 / 32 * 60, 56.25)
        self.assertAlmostEqual(45 / 80 * 60, 33.75)
        self.assertAlmostEqual(45 / 32 * 60, 84.375)
        self.assertAlmostEqual(120 / 80 * 60, 90)
        self.assertAlmostEqual(120 / 32 * 60, 225)
        self.assertAlmostEqual(240 / 80 * 60, 180)
        self.assertAlmostEqual(240 / 32 * 60, 450)


if __name__ == "__main__":
    unittest.main(verbosity=2)

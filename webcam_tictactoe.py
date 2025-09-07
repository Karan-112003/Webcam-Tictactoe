import cv2
import numpy as np
import time

# --- Config: tune these HSV ranges if detection is off ---
# Format: (lower_H, lower_S, lower_V), (upper_H, upper_S, upper_V)
COLORS = {
    'X': ((0, 120, 70), (10, 255, 255)),   # red (lower range)
    'X2': ((170,120,70), (180,255,255)),   # red (upper range wrap)
    'O': ((100, 150, 50), (140, 255, 255)), # blue
}

STEADY_TIME = 0.7  # seconds object must remain in same cell to confirm placement
MIN_CONTOUR_AREA = 500

# --- Tic Tac Toe game logic ---
EMPTY = 0
PLAYER_X = 1
PLAYER_O = 2
SYMBOL = {PLAYER_X: 'X', PLAYER_O: 'O'}

class TicTacToe:
    def __init__(self):
        self.board = [[EMPTY]*3 for _ in range(3)]
        self.current = PLAYER_X
        self.winner = None

    def reset(self):
        self.board = [[EMPTY]*3 for _ in range(3)]
        self.current = PLAYER_X
        self.winner = None

    def place(self, r, c):
        if self.board[r][c] == EMPTY and self.winner is None:
            self.board[r][c] = self.current
            if self.check_win(self.current):
                self.winner = self.current
            elif self.is_full():
                self.winner = 0  # tie
            else:
                self.current = PLAYER_O if self.current == PLAYER_X else PLAYER_X
            return True
        return False

    def is_full(self):
        return all(self.board[r][c] != EMPTY for r in range(3) for c in range(3))

    def check_win(self, player):
        b = self.board
        # rows, cols
        for i in range(3):
            if all(b[i][j] == player for j in range(3)):
                return True
            if all(b[j][i] == player for j in range(3)):
                return True
        # diagonals
        if all(b[i][i] == player for i in range(3)):
            return True
        if all(b[i][2-i] == player for i in range(3)):
            return True
        return False

# --- Utility functions ---

def draw_board(frame, board_obj):
    h, w = frame.shape[:2]
    # draw grid
    thickness = 2
    for i in range(1, 3):
        cv2.line(frame, (0, i*h//3), (w, i*h//3), (200,200,200), thickness)
        cv2.line(frame, (i*w//3, 0), (i*w//3, h), (200,200,200), thickness)
    # draw marks
    for r in range(3):
        for c in range(3):
            val = board_obj.board[r][c]
            cx = c*w//3 + w//6
            cy = r*h//3 + h//6
            if val == PLAYER_X:
                # draw X
                s = min(w,h)//12
                cv2.line(frame, (cx-s, cy-s), (cx+s, cy+s), (0,0,255), 6)
                cv2.line(frame, (cx-s, cy+s), (cx+s, cy-s), (0,0,255), 6)
            elif val == PLAYER_O:
                # draw O
                radius = min(w,h)//12
                cv2.circle(frame, (cx,cy), radius, (255,0,0), 6)
    # status text
    status = ""
    if board_obj.winner is None:
        status = f"Turn: {SYMBOL[board_obj.current]}"
    elif board_obj.winner == 0:
        status = "Tie! Press 'r' to restart"
    else:
        status = f"{SYMBOL[board_obj.winner]} wins! Press 'r' to restart"
    cv2.putText(frame, status, (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)

def map_point_to_cell(pt, frame_shape):
    x, y = pt
    h, w = frame_shape[:2]
    col = min(2, x * 3 // w)
    row = min(2, y * 3 // h)
    return int(row), int(col)

# --- Main loop ---

def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Cannot open webcam")
        return

    game = TicTacToe()

    last_cell = None
    last_time = 0

    print("Controls: 'q' quit, 'r' reset, 'c' calibrate HSV by clicking")

    calibrate = False
    hsv_frame = None

    def click_event(event, x, y, flags, param):
        nonlocal hsv_frame
        if event == cv2.EVENT_LBUTTONDOWN and hsv_frame is not None:
            px = hsv_frame[y, x]
            print("Clicked HSV:", px)

    cv2.namedWindow('TicTacToe')
    cv2.setMouseCallback('TicTacToe', click_event)

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        hsv_frame = hsv

        # create masks
        mask_x1 = cv2.inRange(hsv, np.array(COLORS['X'][0]), np.array(COLORS['X'][1]))
        mask_x2 = cv2.inRange(hsv, np.array(COLORS['X2'][0]), np.array(COLORS['X2'][1]))
        mask_x = cv2.bitwise_or(mask_x1, mask_x2)
        mask_o = cv2.inRange(hsv, np.array(COLORS['O'][0]), np.array(COLORS['O'][1]))

        # choose which mask to look at depending on whose turn
        mask = mask_x if game.current == PLAYER_X else mask_o

        # morphological clean up
        kernel = np.ones((5,5),np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_DILATE, kernel)

        # find contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        center = None
        if contours:
            # pick largest contour above area threshold
            c = max(contours, key=cv2.contourArea)
            if cv2.contourArea(c) > MIN_CONTOUR_AREA:
                M = cv2.moments(c)
                if M['m00'] != 0:
                    cx = int(M['m10']/M['m00'])
                    cy = int(M['m01']/M['m00'])
                    center = (cx, cy)
                    cv2.circle(frame, center, 8, (0,255,255), -1)
                    x,y,wc,hc = cv2.boundingRect(c)
                    cv2.rectangle(frame, (x,y), (x+wc, y+hc), (0,255,255), 2)

        # drawing board and marks
        draw_board(frame, game)

        # display mask preview small
        h,w = frame.shape[:2]
        mask_rgb = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        mask_small = cv2.resize(mask_rgb, (w//4, h//4))
        frame[0:h//4, w-w//4:w] = mask_small

        # steady detection logic
        if center is not None:
            cell = map_point_to_cell(center, frame.shape)
            # mark the cell location on screen
            cx = cell[1]*w//3 + w//6
            cy = cell[0]*h//3 + h//6
            cv2.circle(frame, (cx,cy), 20, (0,255,0), 3)

            if cell == last_cell:
                if time.time() - last_time >= STEADY_TIME:
                    placed = game.place(cell[0], cell[1])
                    if placed:
                        print(f"Placed {SYMBOL[game.current==PLAYER_X and PLAYER_O or PLAYER_X]} at {cell}")
                    last_cell = None
                    last_time = 0
            else:
                last_cell = cell
                last_time = time.time()
        else:
            last_cell = None
            last_time = 0

        cv2.imshow('TicTacToe', frame)

        key = cv2.waitKey(30) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('r'):
            game.reset()
        elif key == ord('c'):
            print("Click on the TicTacToe window to print HSV values of that pixel (useful for calibration)")

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()

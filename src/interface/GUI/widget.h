#ifndef WIDGET
#define WIDGET

#include <memory>
#include <string>
#include <windows.h>
#include <gdiplus.h>
#pragma comment(lib, "gdiplus.lib")

// Forward declaration for EasyX types
struct ExMessage;

enum WidgetType :int {
	Black,
	White,
	HighLight,
	BlackPV,
	WhitePV,
	SearchedMoves,
	SearchingMove,
	EmptyCell,
	Cursor,
	Button,
	infoCell,
};

class Widget {
	std::string text;
	bool isin = false, isclick = false, active = true;
	int x = 0, y = 0, w = 0, h = 0, type = 0;
	std::shared_ptr<Gdiplus::Graphics> graphics;

	void showTextInMiddle(int size, int thick);

public:
	Widget(int _x, int _y, int _w, int _h, int _type,
		std::string _text, std::shared_ptr<Gdiplus::Graphics> _graphics) :
		x(_x), y(_y), w(_w), h(_h),
		type(_type), text(_text), graphics(_graphics) {
	}
	void set_type(int _type) { type = _type; }
	void set_text(std::string _text) { text = _text; }

	bool update(ExMessage msg);
	void show();
};
#endif
